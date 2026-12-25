"""SupportPulse app factory: secure feedback analysis, review queue and manager console."""

import csv
import json
import os
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from functools import wraps
from io import BytesIO, StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from reportlab.pdfgen import canvas
from werkzeug.security import check_password_hash, generate_password_hash

from app.store import audit, connection, init
from app.workflow import AGENTS, aggregate_report, record
from src.data.reviews import clean_text, quality_frame
from src.models.experiment import predict_one
from src.utils.paths import ROOT

load_dotenv(ROOT / ".env")


def create_app(options=None):
    """Require private secret and initialize server-owned role storage."""
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.getenv("PULSE_SECRET"),
        DATABASE=os.getenv("PULSE_DB", str(ROOT / "runtime/pulse.sqlite3")),
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("PULSE_HTTPS") == "1",
    )
    if options:
        app.config.update(options)
    if not app.secret_key:
        raise RuntimeError("Set PULSE_SECRET in .env")
    init(app.config["DATABASE"])

    def db():
        return connection(app.config["DATABASE"])

    @app.template_filter("riga")
    def riga(stamp):
        try:
            return (
                datetime.fromisoformat(stamp)
                .replace(tzinfo=UTC)
                .astimezone(ZoneInfo("Europe/Riga"))
                .strftime("%d %b %H:%M")
            )
        except (ValueError, TypeError):
            return stamp

    @app.before_request
    def identity():
        g.account = None
        if "account_id" in session:
            with db() as c:
                g.account = c.execute(
                    "SELECT id,email,access FROM account WHERE id=? AND enabled=1",
                    (session["account_id"],),
                ).fetchone()
            if not g.account:
                session.clear()
        if request.method == "POST":
            key = request.form.get("csrf") or request.headers.get("X-CSRF-Token")
            if not key or not secrets.compare_digest(key, session.get("csrf", "")):
                abort(400)

    @app.context_processor
    def shared():
        session.setdefault("csrf", secrets.token_urlsafe(32))
        return {"csrf": session["csrf"], "agents": AGENTS}

    def guard(manager=False):
        def outer(fn):
            @wraps(fn)
            def inner(*a, **kw):
                if not g.account:
                    return redirect(url_for("sign_in"))
                if manager and g.account["access"] != "manager":
                    abort(403)
                return fn(*a, **kw)

            return inner

        return outer

    def own():
        return ("1=1", []) if g.account["access"] == "manager" else ("owner=?", [g.account["id"]])

    def selected(c):
        row = c.execute("SELECT * FROM model WHERE deployed=1").fetchone()
        if not row:
            raise ValueError("No active model")
        file = (ROOT / row["artifact"]).resolve()
        if not file.is_relative_to(ROOT):
            raise ValueError("Invalid artifact")
        return row, joblib.load(file)

    def evaluate(c, text, source, bundle=None):
        clean = clean_text(text)
        source = str(source).strip().lower()[:60] or "manual"
        if not 2 <= len(clean) <= 2000:
            raise ValueError("Feedback must be 2–2000 characters")
        row, artifact = bundle or selected(c)
        r = predict_one(artifact["pipeline"], clean, artifact["threshold"])
        fid = c.execute(
            "INSERT INTO feedback(owner,model_id,message,source,sentiment,negative,routing,explanation) VALUES(?,?,?,?,?,?,?,?)",
            (
                g.account["id"],
                row["id"],
                clean,
                source,
                r["sentiment"],
                r["negative_probability"],
                r["route"],
                json.dumps(r),
            ),
        ).lastrowid
        record(c, fid, r, source)
        audit(c, g.account["id"], "Feedback analysed", fid)
        return {"id": fid, "message": clean, "source": source, **r}

    @app.route("/signin", methods=["GET", "POST"])
    def sign_in():
        if request.method == "POST":
            with db() as c:
                user = c.execute(
                    "SELECT * FROM account WHERE email=? AND enabled=1",
                    (request.form.get("username", "").strip(),),
                ).fetchone()
                if user and check_password_hash(user["password"], request.form.get("password", "")):
                    session.clear()
                    session["account_id"] = user["id"]
                    session.permanent = True
                    audit(c, user["id"], "Signed in")
                    return redirect(url_for("overview"))
                audit(c, None, "Rejected login")
                flash("Invalid credentials", "danger")
        return render_template("signin.html")

    @app.post("/signout")
    @guard()
    def sign_out():
        with db() as c:
            audit(c, g.account["id"], "Signed out")
        session.clear()
        return redirect(url_for("sign_in"))

    @app.get("/")
    @guard()
    def overview():
        cond, args = own()
        with db() as c:
            counts = dict(
                c.execute(
                    "SELECT COUNT(*) AS total, COALESCE(SUM(sentiment='Negative'),0) AS negative, COALESCE(SUM(disposition='Open' AND routing!='Routine queue'),0) AS open_reviews FROM feedback WHERE "
                    + cond,
                    args,
                ).fetchone()
            )
            rows = c.execute(
                "SELECT * FROM feedback WHERE " + cond + " ORDER BY id DESC LIMIT 8",
                args,
            ).fetchall()
            mod = c.execute("SELECT * FROM model WHERE deployed=1").fetchone()
        metrics = json.loads(mod["metrics"]) if mod else {}
        return render_template("workspace.html", page="Overview", counts=counts, rows=rows, metrics=metrics)

    @app.route("/analyse", methods=["GET", "POST"])
    @guard()
    def analyse():
        results = []
        if request.method == "POST":
            try:
                with db() as c:
                    results = [
                        evaluate(
                            c,
                            request.form.get("message", ""),
                            request.form.get("source", "manual"),
                        )
                    ]
            except ValueError as e:
                flash(str(e), "danger")
        return render_template("workspace.html", page="Analyse feedback", results=results)

    @app.post("/analyse/batch")
    @guard()
    def batch():
        try:
            data = pd.read_csv(request.files["file"].stream)
            if "text" not in data or not 1 <= len(data) <= 500 or data.text.isna().any():
                raise ValueError("CSV needs a text column and 1–500 nonempty rows")
            if not data.text.map(lambda x: 2 <= len(clean_text(x)) <= 2000).all():
                raise ValueError("Every row must contain valid feedback")
            with db() as c:
                artifact = selected(c)
                results = [
                    evaluate(c, row.text, getattr(row, "source", "batch"), artifact) for row in data.itertuples()
                ]
            return render_template("workspace.html", page="Analyse feedback", results=results)
        except (ValueError, KeyError, pd.errors.ParserError) as e:
            flash(str(e), "danger")
            return redirect(url_for("analyse"))

    @app.post("/api/sentiment")
    @guard()
    def api_sentiment():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="JSON object required"), 400
        try:
            with db() as c:
                return jsonify(evaluate(c, data.get("text", ""), data.get("source", "api")))
        except ValueError as e:
            return jsonify(error=str(e)), 400

    @app.get("/queue")
    @guard()
    def queue():
        cond, args = own()
        filter_by = request.args.get("filter", "all")
        if filter_by == "pending":
            cond += " AND disposition='Open' AND routing!='Routine queue'"
        elif filter_by in ("Negative", "Positive"):
            cond += " AND sentiment=?"
            args.append(filter_by)
        with db() as c:
            rows = c.execute(
                "SELECT * FROM feedback WHERE " + cond + " ORDER BY negative DESC,id DESC LIMIT 500",
                args,
            ).fetchall()
        return render_template("workspace.html", page="Review queue", rows=rows, filter_by=filter_by)

    @app.post("/queue/<int:fid>/review")
    @guard()
    def review(fid):
        cond, args = own()
        decision = request.form.get("decision")
        if decision not in ("Reviewed", "Open"):
            abort(400)
        with db() as c:
            q = c.execute(
                "UPDATE feedback SET disposition=? WHERE id=? AND " + cond,
                [decision, fid, *args],
            )
            if q.rowcount != 1:
                abort(404)
            audit(c, g.account["id"], "Human review updated", fid)
        return redirect(url_for("queue"))

    @app.get("/activity")
    @guard()
    def activity():
        with db() as c:
            q = "SELECT e.*,f.owner FROM agent_event e JOIN feedback f ON f.id=e.feedback_id"
            args = []
            if g.account["access"] != "manager":
                q += " WHERE f.owner=?"
                args = [g.account["id"]]
            rows = c.execute(q + " ORDER BY id DESC LIMIT 300", args).fetchall()
        return render_template("workspace.html", page="Agent activity", rows=rows)

    @app.get("/insights")
    @guard()
    def insights():
        cond, args = own()
        source = request.args.get("source", "")
        with db() as c:
            if source:
                cond += " AND source=?"
                args.append(source)
            rows = c.execute(
                "SELECT source,sentiment,COUNT(*) AS total,AVG(negative) AS mean FROM feedback WHERE "
                + cond
                + " GROUP BY source,sentiment ORDER BY source",
                args,
            ).fetchall()
            model = c.execute("SELECT * FROM model WHERE deployed=1").fetchone()
        return render_template(
            "workspace.html",
            page="Insight lab",
            rows=rows,
            metrics=json.loads(model["metrics"]) if model else {},
            source=source,
            charts=[
                "source_balance",
                "length_distribution",
                "length_boxplot",
                "model_comparison",
                "confusion_matrix",
                "precision_recall",
                "roc",
                "word_importance",
            ],
        )

    @app.get("/visual/<key>")
    @guard()
    def visual(key):
        if key not in [
            "source_balance",
            "length_distribution",
            "length_boxplot",
            "model_comparison",
            "confusion_matrix",
            "precision_recall",
            "roc",
            "word_importance",
        ]:
            abort(404)
        with db() as c:
            row = c.execute("SELECT artifact FROM model WHERE deployed=1").fetchone()
        if not row:
            abort(404)
        p = (ROOT / row["artifact"]).parent / "charts" / f"{key}.png"
        if not p.exists():
            abort(404)
        return send_file(p)

    @app.route("/data", methods=["GET", "POST"])
    @guard()
    def data():
        if request.method == "POST":
            try:
                file = request.files["file"]
                raw = (
                    pd.read_excel(file.stream) if file.filename.lower().endswith(".xlsx") else pd.read_csv(file.stream)
                )
                clean, q = quality_frame(raw)
                if clean.empty:
                    raise ValueError("No valid records")
                folder = ROOT / "runtime/uploads"
                folder.mkdir(parents=True, exist_ok=True)
                p = folder / (uuid.uuid4().hex + ".csv")
                clean.to_csv(p, index=False)
                with db() as c:
                    c.execute(
                        "INSERT INTO dataset(owner,title,location,count,status) VALUES(?,?,?,?,?)",
                        (
                            g.account["id"],
                            Path(file.filename).name,
                            str(p.relative_to(ROOT)),
                            len(clean),
                            "Pending",
                        ),
                    )
                    audit(c, g.account["id"], "Data validated", json.dumps(q))
                flash("Saved validation report " + json.dumps(q))
            except (ValueError, KeyError, pd.errors.ParserError) as e:
                flash(str(e), "danger")
        with db() as c:
            if g.account["access"] == "manager":
                rows = c.execute("SELECT * FROM dataset").fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM dataset WHERE owner=? OR owner IS NULL",
                    (g.account["id"],),
                ).fetchall()
        return render_template("workspace.html", page="Data workspace", rows=rows)

    @app.post("/data/<int:did>/<action>")
    @guard(True)
    def dataset_action(did, action):
        with db() as c:
            if action == "approve":
                c.execute(
                    "UPDATE dataset SET status='Approved' WHERE id=? AND owner IS NOT NULL",
                    (did,),
                )
            elif action == "delete":
                row = c.execute(
                    "SELECT location FROM dataset WHERE id=? AND owner IS NOT NULL",
                    (did,),
                ).fetchone()
                if row and not c.execute("SELECT 1 FROM model WHERE dataset_id=?", (did,)).fetchone():
                    (ROOT / row["location"]).unlink(missing_ok=True)
                    c.execute("DELETE FROM dataset WHERE id=?", (did,))
            else:
                abort(400)
            audit(c, g.account["id"], "Dataset " + action, did)
        return redirect(url_for("data"))

    @app.get("/models")
    @guard(True)
    def registry():
        with db() as c:
            rows = c.execute("SELECT * FROM model ORDER BY id DESC").fetchall()
            datasets = c.execute("SELECT * FROM dataset WHERE status LIKE 'Approved%'").fetchall()
        return render_template("workspace.html", page="Model registry", rows=rows, datasets=datasets)

    @app.post("/models/train")
    @guard(True)
    def train():
        from src.pipeline import run

        did = request.form.get("dataset_id", type=int)
        with db() as c:
            dataset = c.execute("SELECT * FROM dataset WHERE id=? AND status LIKE 'Approved%'", (did,)).fetchone()
        if not dataset:
            abort(400)
        version = "experiment-" + uuid.uuid4().hex[:10]
        out = ROOT / "models" / version
        try:
            uploaded = None if dataset["owner"] is None else ROOT / dataset["location"]
            result = run(out, uploaded)
            with db() as c:
                c.execute(
                    "INSERT INTO model(dataset_id,title,artifact,metrics) VALUES(?,?,?,?)",
                    (
                        did,
                        version,
                        str((out / "sentiment.joblib").relative_to(ROOT)),
                        json.dumps(result),
                    ),
                )
                audit(c, g.account["id"], "Model trained", version)
            flash("Experiment saved. Inspect metrics before activation.")
        except (ValueError, KeyError) as e:
            flash("Training failed: " + str(e), "danger")
        return redirect(url_for("registry"))

    @app.post("/models/<int:mid>/activate")
    @guard(True)
    def activate(mid):
        with db() as c:
            if not c.execute("SELECT id FROM model WHERE id=?", (mid,)).fetchone():
                abort(404)
            c.execute("UPDATE model SET deployed=0")
            c.execute("UPDATE model SET deployed=1 WHERE id=?", (mid,))
            audit(c, g.account["id"], "Model activated", mid)
        return redirect(url_for("registry"))

    @app.route("/team", methods=["GET", "POST"])
    @guard(True)
    def team():
        with db() as c:
            if request.method == "POST":
                u = request.form.get("username", "").strip()
                p = request.form.get("password", "")
                role = request.form.get("access", "")
                if not u or len(p) < 12 or role not in ("manager", "analyst"):
                    flash("Use username, 12+ character password and valid role", "danger")
                elif c.execute("SELECT id FROM account WHERE email=?", (u,)).fetchone():
                    flash("Account exists", "danger")
                else:
                    c.execute(
                        "INSERT INTO account(email,password,access) VALUES(?,?,?)",
                        (u, generate_password_hash(p), role),
                    )
                    audit(c, g.account["id"], "Account created", u)
            rows = c.execute("SELECT id,email,access,enabled FROM account").fetchall()
        return render_template("workspace.html", page="Access management", rows=rows)

    @app.post("/team/<int:uid>/update")
    @guard(True)
    def team_update(uid):
        if uid == g.account["id"]:
            abort(400)
        enabled = request.form.get("enabled", type=int)
        role = request.form.get("access")
        if enabled not in (0, 1) or role not in ("manager", "analyst"):
            abort(400)
        with db() as c:
            c.execute("UPDATE account SET enabled=?,access=? WHERE id=?", (enabled, role, uid))
            audit(c, g.account["id"], "Account access updated", uid)
        return redirect(url_for("team"))

    @app.get("/audit")
    @guard(True)
    def audit_log():
        with db() as c:
            rows = c.execute("SELECT * FROM audit_event ORDER BY id DESC LIMIT 500").fetchall()
        return render_template("workspace.html", page="Audit trail", rows=rows)

    @app.get("/export/<fmt>")
    @guard()
    def export(fmt):
        cond, args = own()
        with db() as c:
            rows = c.execute(
                "SELECT id,source,sentiment,negative,routing,disposition,created_at FROM feedback WHERE " + cond,
                args,
            ).fetchall()
            audit(c, g.account["id"], "Export", fmt)
        if fmt == "csv":
            f = StringIO()
            w = csv.writer(f)
            w.writerow(
                [
                    "id",
                    "source",
                    "sentiment",
                    "negative_probability",
                    "routing",
                    "disposition",
                    "utc",
                ]
            )
            w.writerows(tuple(a) for a in rows)
            return Response(
                f.getvalue(),
                mimetype="text/csv",
                headers={"Content-Disposition": "attachment;filename=feedback.csv"},
            )
        if fmt == "pdf":
            f = BytesIO()
            p = canvas.Canvas(f)
            p.setTitle("SupportPulse feedback summary")
            y = 795
            p.setFont("Helvetica-Bold", 17)
            p.drawString(40, y, "SupportPulse Feedback Summary")
            y -= 28
            for r in rows:
                if y < 50:
                    p.showPage()
                    y = 795
                p.setFont("Helvetica", 10)
                p.drawString(
                    40,
                    y,
                    f"{r['id']} | {r['source'][:20]} | {r['sentiment']} | {r['negative']:.1%} | {r['routing'][:42]} | {r['disposition']}",
                )
                y -= 17
            p.save()
            f.seek(0)
            return send_file(f, download_name="feedback.pdf", as_attachment=True)
        abort(404)

    @app.post("/report/send")
    @guard(True)
    def report_send():
        try:
            with db() as c:
                r = aggregate_report(c)
                audit(c, g.account["id"], "Aggregate report", r.get("status"))
                flash(str(r))
        except Exception as e:
            flash("Delivery error: " + type(e).__name__, "danger")
        return redirect(url_for("activity"))

    @app.route("/account", methods=["GET", "POST"])
    @guard()
    def account():
        if request.method == "POST":
            with db() as c:
                old = c.execute("SELECT password FROM account WHERE id=?", (g.account["id"],)).fetchone()[0]
                new = request.form.get("new", "")
                if len(new) < 12 or not check_password_hash(old, request.form.get("old", "")):
                    flash("Password check failed or too short", "danger")
                else:
                    c.execute(
                        "UPDATE account SET password=? WHERE id=?",
                        (generate_password_hash(new), g.account["id"]),
                    )
                    audit(c, g.account["id"], "Password updated")
                    flash("Password updated")
        return render_template("workspace.html", page="Account")

    return app

"""Regression tests for the independent sentiment app, data, and model."""

import io
import json
import joblib
import pandas as pd
import pytest
from src.utils.paths import ROOT
from src.data.reviews import split_data, quality_frame, clean_text
from src.models.experiment import predict_one
from app.main import create_app
from app.store import connection


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("MANAGER_PASSWORD", "manager-test-only")
    monkeypatch.setenv("ANALYST_PASSWORD", "analyst-test-only")
    return create_app({"TESTING": True, "SECRET_KEY": "testing-only-secret", "DATABASE": str(tmp_path / "pulse.db")})


def login(c, user, pw):
    c.get("/signin")
    with c.session_transaction() as s:
        csrf = s["csrf"]
    return c.post("/signin", data={"username": user, "password": pw, "csrf": csrf}, follow_redirects=True)


def token(c):
    c.get("/")
    with c.session_transaction() as s:
        return s["csrf"]


def test_published_dataset():
    a, b, c, q = split_data()
    assert q["raw_rows"] == 2000 and q["clean_rows"] == 1983
    assert not set(a.text) & set(b.text) and not set(a.text) & set(c.text) and not set(b.text) & set(c.text)


def test_invalid_schema_and_duplicates():
    with pytest.raises(ValueError):
        quality_frame(pd.DataFrame({"foo": [1]}))
    x, q = quality_frame(
        pd.DataFrame(
            {"text": [" bad service ", "bad service", None, "ok"], "label": [0, 0, 1, 7], "source": ["test"] * 4}
        )
    )
    assert len(x) == 1 and q["duplicates_removed"] == 1


def test_identifier_redaction():
    assert "[email]" in clean_text("Contact test@example.com")


def test_evaluation():
    m = json.loads((ROOT / "models/metrics.json").read_text())
    assert len(m["models"]) == 3 and m["test"]["macro_f1"] > 0.7
    assert 0 < m["escalation"]["threshold"] < 1


def test_prediction_real():
    b = joblib.load(ROOT / "models/sentiment.joblib")
    r = predict_one(b["pipeline"], "the product broke and service was awful", b["threshold"])
    assert 0 <= r["negative_probability"] <= 1
    assert r == predict_one(b["pipeline"], "the product broke and service was awful", b["threshold"])


def test_failed_login(app):
    c = app.test_client()
    assert b"Invalid credentials" in login(c, "manager", "wrong").data


def test_authentication_and_csrf(app):
    c = app.test_client()
    assert c.get("/queue").status_code == 302
    login(c, "analyst", "analyst-test-only")
    assert all(c.get(p).status_code == 403 for p in ["/models", "/audit", "/team"])
    assert c.post("/analyse", data={"message": "Bad service"}).status_code == 400


def test_isolated_review_and_agent_history(app):
    m = app.test_client()
    login(m, "manager", "manager-test-only")
    r = m.post(
        "/api/sentiment",
        json={"text": "terrible food and rude staff", "source": "yelp"},
        headers={"X-CSRF-Token": token(m)},
    )
    assert r.status_code == 200
    a = app.test_client()
    login(a, "analyst", "analyst-test-only")
    assert b"terrible food" not in a.get("/queue").data
    assert a.post("/queue/1/review", data={"csrf": token(a), "decision": "Reviewed"}).status_code == 404
    r = a.post("/api/sentiment", json={"text": "Very helpful service"}, headers={"X-CSRF-Token": token(a)})
    assert r.status_code == 200
    assert a.post("/queue/2/review", data={"csrf": token(a), "decision": "Reviewed"}).status_code == 302
    with connection(app.config["DATABASE"]) as c:
        assert c.execute("SELECT COUNT(*) FROM agent_event").fetchone()[0] == 16
        assert c.execute("SELECT disposition FROM feedback WHERE id=2").fetchone()[0] == "Reviewed"


def test_batch_and_download(app):
    a = app.test_client()
    login(a, "analyst", "analyst-test-only")
    r = a.post(
        "/analyse/batch",
        data={
            "csrf": token(a),
            "file": (io.BytesIO(b"text,source\nBad experience,web\nGood service,web\n"), "sample.csv"),
        },
    )
    assert r.status_code == 200 and b"SP-2" in r.data
    assert a.get("/export/csv").status_code == 200 and a.get("/export/pdf").data.startswith(b"%PDF")


def test_routes(app):
    c = app.test_client()
    login(c, "manager", "manager-test-only")
    for p in [
        "/",
        "/analyse",
        "/queue",
        "/activity",
        "/insights",
        "/data",
        "/models",
        "/team",
        "/audit",
        "/account",
        "/visual/roc",
    ]:
        assert c.get(p).status_code == 200


def test_dataset_upload_and_approval(app):
    a = app.test_client()
    login(a, "analyst", "analyst-test-only")
    r = a.post(
        "/data",
        data={
            "csrf": token(a),
            "file": (
                io.BytesIO(b"text,label,source\nGreat experience,1,web\nTerrible experience,0,web\n"),
                "feedback.csv",
            ),
        },
    )
    assert r.status_code == 200 and b"feedback.csv" in r.data
    assert a.post("/data/2/approve", data={"csrf": token(a)}).status_code == 403
    m = app.test_client()
    login(m, "manager", "manager-test-only")
    assert m.post("/data/2/approve", data={"csrf": token(m)}).status_code == 302
    with connection(app.config["DATABASE"]) as c:
        assert c.execute("SELECT status FROM dataset WHERE id=2").fetchone()[0] == "Approved"


def test_user_management(app):
    m = app.test_client()
    login(m, "manager", "manager-test-only")
    r = m.post(
        "/team",
        data={"csrf": token(m), "username": "additional", "password": "test-additional-pw", "access": "analyst"},
    )
    assert r.status_code == 200
    assert m.post("/team/3/update", data={"csrf": token(m), "access": "analyst", "enabled": 0}).status_code == 302
    a = app.test_client()
    assert b"Invalid credentials" in login(a, "additional", "test-additional-pw").data

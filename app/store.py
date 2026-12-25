"""SQLite persistence, credential hashing and append-only activity log."""

import os
import sqlite3
from pathlib import Path

from werkzeug.security import generate_password_hash

from src.utils.paths import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS account(id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL, access TEXT NOT NULL CHECK(access IN ('manager','analyst')), enabled INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS dataset(id INTEGER PRIMARY KEY, owner INTEGER REFERENCES account(id), title TEXT NOT NULL, location TEXT, count INTEGER, status TEXT DEFAULT 'Pending', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS model(id INTEGER PRIMARY KEY, dataset_id INTEGER REFERENCES dataset(id), title TEXT, artifact TEXT, metrics TEXT, deployed INTEGER DEFAULT 0, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, owner INTEGER REFERENCES account(id), model_id INTEGER REFERENCES model(id), message TEXT, source TEXT, sentiment TEXT, negative REAL, routing TEXT, explanation TEXT, disposition TEXT DEFAULT 'Open', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS agent_event(id INTEGER PRIMARY KEY, feedback_id INTEGER REFERENCES feedback(id), agent TEXT, result TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS audit_event(id INTEGER PRIMARY KEY, owner INTEGER REFERENCES account(id), event TEXT, ref TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


def connection(location=None):
    """Open an independent connection and enforce foreign keys."""
    p = Path(location or os.environ.get("PULSE_DB", str(ROOT / "runtime/pulse.sqlite3")))
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init(location=None):
    """Create schema, seed private demo users and register actual model artifact."""
    with connection(location) as c:
        c.executescript(SCHEMA)
        for role in ("manager", "analyst"):
            pw = os.environ.get(role.upper() + "_PASSWORD")
            if pw:
                c.execute(
                    "INSERT OR IGNORE INTO account(email,password,access) VALUES(?,?,?)",
                    (role, generate_password_hash(pw), role),
                )
        if not c.execute("SELECT id FROM dataset").fetchone():
            c.execute(
                "INSERT INTO dataset(title,location,count,status) VALUES(?,?,?,?)",
                (
                    "UCI Amazon + Yelp official benchmark",
                    "data/processed/raw_selected.csv",
                    2000,
                    "Approved for development",
                ),
            )
        if not c.execute("SELECT id FROM model").fetchone() and (ROOT / "models/metrics.json").exists():
            c.execute(
                "INSERT INTO model(dataset_id,title,artifact,metrics,deployed) VALUES(1,?,?,?,1)",
                (
                    "Reference experiment",
                    "models/sentiment.joblib",
                    (ROOT / "models/metrics.json").read_text(),
                ),
            )


def audit(c, owner, event, ref=""):
    """Store ID and action without raw review text or secrets."""
    c.execute(
        "INSERT INTO audit_event(owner,event,ref) VALUES(?,?,?)",
        (owner, event, str(ref)[:300]),
    )

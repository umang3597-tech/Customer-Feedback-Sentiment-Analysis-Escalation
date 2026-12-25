"""Umang's eight original support roles, adapted to feedback sentiment and escalation."""

import json
import os
import urllib.request

from src.utils.paths import ROOT

AGENTS = json.loads((ROOT / "config/roles.json").read_text())


def record(c, fid, result, source):
    """Generate transparent workflow records; actual ML is executed by sentiment role."""
    p = result["negative_probability"]
    route = result["route"]
    terms = ", ".join(result["terms"]) or "None identified"
    out = {
        "EMP-02": f"Validated feedback {fid}; source {source}; no account credentials needed.",
        "EMP-03": "Registered feedback as quality-review case; complaint category not predicted by this experiment.",
        "EMP-04": f"Actual model: {result['sentiment']}; negative probability {p:.1%}; route {route}; supporting terms: {terms}.",
        "EMP-05": "Policy not supplied. Refer to authorized service policy; do not promise compensation.",
        "EMP-06": (
            "Draft: Thank you for your feedback. I am sorry the experience did not meet expectations. A specialist can review it."
            if result["sentiment"] == "Negative"
            else "Draft: Thank you for sharing your experience. Your feedback helps our service team improve."
        ),
        "EMP-07": f"Human approval required. Suggested priority: {route}. No customer reply sent.",
        "EMP-08": f"One classified feedback item counted for source {source}. No CSAT metric inferred.",
        "EMP-01": f"All seven role records prepared for feedback {fid}; {route}.",
    }
    for a in AGENTS[1:] + AGENTS[:1]:
        c.execute(
            "INSERT INTO agent_event(feedback_id,agent,result) VALUES(?,?,?)",
            (fid, a["id"] + " " + a["name"], out[a["id"]]),
        )


def aggregate_report(c):
    """Optional bridge posts aggregate counts only to a separately configured project Apps Script."""
    endpoint = os.environ.get("PULSE_WEBHOOK", "")
    key = os.environ.get("PULSE_BRIDGE_KEY", "")
    if not endpoint or not key:
        return {"status": "Not configured"}
    if not endpoint.startswith("https://script.google.com/macros/s/") or not endpoint.endswith("/exec"):
        raise ValueError("Invalid Apps Script HTTPS endpoint")
    summary = [dict(r) for r in c.execute("SELECT sentiment, COUNT(*) AS total FROM feedback GROUP BY sentiment")]
    req = urllib.request.Request(
        endpoint,
        data=json.dumps({"key": key, "summary": summary}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        response = json.load(r)
    if not response.get("ok"):
        raise ValueError("Bridge rejected summary")
    return response

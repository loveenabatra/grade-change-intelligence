"""
feedback_store.py
------------------
Lightweight SQLite store that records every operator decision (accept/reject)
on a system suggestion. This closes the loop the brief asks for:
    "Solution should allow a user to accept or reject a suggestion. The user
    responses must be recorded to evaluate the quality/accuracy of suggestions."

No external DB server needed -- a single local file `feedback/feedback.db`,
perfect for a beginner setup on a laptop.
"""

import sqlite3
from datetime import datetime, timezone

DB_PATH = "feedback/feedback.db"


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_id INTEGER,
            t INTEGER,
            suggestion TEXT,
            source_tags TEXT,
            predicted_deviation_pct REAL,
            decision TEXT,
            operator_comment TEXT
        )
    """)
    return conn


def log_feedback(event_id, t, suggestion, source_tags, predicted_deviation_pct, decision, comment=""):
    conn = _connect()
    conn.execute(
        "INSERT INTO feedback (timestamp, event_id, t, suggestion, source_tags, "
        "predicted_deviation_pct, decision, operator_comment) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            datetime.now(timezone.utc).isoformat(),
            int(event_id), int(t), suggestion, ", ".join(source_tags),
            float(predicted_deviation_pct), decision, comment,
        ),
    )
    conn.commit()
    conn.close()


def get_all_feedback():
    import pandas as pd
    conn = _connect()
    df = pd.read_sql_query("SELECT * FROM feedback ORDER BY id DESC", conn)
    conn.close()
    return df


def acceptance_rate():
    df = get_all_feedback()
    if df.empty:
        return None
    return (df["decision"] == "accept").mean()

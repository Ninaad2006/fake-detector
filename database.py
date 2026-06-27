"""
database.py — Analysis history + monitoring storage
Updated: all history operations accept an optional user_id so each user
only sees their own analysis history.
"""

import sqlite3
from datetime import datetime

DB_NAME = "history.db"


def _conn():
    c = sqlite3.connect(DB_NAME)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER DEFAULT NULL,
                username      TEXT,
                platform      TEXT,
                prediction    TEXT,
                risk_score    INTEGER,
                risk_level    TEXT,
                confidence    REAL,
                followers     INTEGER,
                following     INTEGER,
                posts         INTEGER,
                bio_length    INTEGER,
                is_verified   INTEGER,
                spam_score    INTEGER,
                face_detected INTEGER,
                clone_detected INTEGER,
                analyzed_at   TEXT
            )
        """)
        try:
            conn.execute("ALTER TABLE history ADD COLUMN user_id INTEGER DEFAULT NULL")
        except Exception:
            pass
        conn.commit()
    print("Database initialized!")


def save_analysis(result: dict, user_id=None) -> None:
    with _conn() as conn:
        conn.execute("""
            INSERT INTO history (
                user_id, username, platform, prediction, risk_score,
                risk_level, confidence, followers, following,
                posts, bio_length, is_verified, spam_score,
                face_detected, clone_detected, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            result["data"]["username"],
            result["platform"],
            result["prediction"],
            result.get("risk_score", 0),
            result.get("risk_level", ""),
            result.get("confidence", 0),
            result["data"]["followers"],
            result["data"]["following"],
            result["data"].get("posts", result["data"].get("tweets", 0)),
            result["data"]["bio_length"],
            1 if result["data"]["is_verified"] else 0,
            result.get("spam", {}).get("spam_score", 0),
            1 if result.get("face", {}).get("has_face") else 0,
            1 if result.get("clone", {}).get("is_clone") else 0,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ))
        conn.commit()


def get_history(limit=50, user_id=None):
    with _conn() as conn:
        if user_id is not None:
            cursor = conn.execute(
                "SELECT * FROM history WHERE user_id = ? ORDER BY analyzed_at DESC LIMIT ?",
                (user_id, limit),
            )
        else:
            cursor = conn.execute(
                "SELECT * FROM history ORDER BY analyzed_at DESC LIMIT ?", (limit,)
            )
        return [dict(row) for row in cursor.fetchall()]


def get_stats(user_id=None):
    with _conn() as conn:
        if user_id is not None:
            cursor = conn.execute("""
                SELECT COUNT(*),
                       SUM(CASE WHEN prediction='fake' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN prediction='real' THEN 1 ELSE 0 END),
                       AVG(risk_score),
                       SUM(CASE WHEN clone_detected=1 THEN 1 ELSE 0 END)
                FROM history WHERE user_id = ?
            """, (user_id,))
        else:
            cursor = conn.execute("""
                SELECT COUNT(*),
                       SUM(CASE WHEN prediction='fake' THEN 1 ELSE 0 END),
                       SUM(CASE WHEN prediction='real' THEN 1 ELSE 0 END),
                       AVG(risk_score),
                       SUM(CASE WHEN clone_detected=1 THEN 1 ELSE 0 END)
                FROM history
            """)
        row = cursor.fetchone()
        return {
            "total":        row[0] or 0,
            "fake_count":   row[1] or 0,
            "real_count":   row[2] or 0,
            "avg_risk":     round(row[3] or 0, 1),
            "clones_found": row[4] or 0,
        }


def delete_history(user_id=None):
    with _conn() as conn:
        if user_id is not None:
            conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
        else:
            conn.execute("DELETE FROM history")
        conn.commit()


def init_monitoring():
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS monitored_accounts (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                username        TEXT UNIQUE,
                platform        TEXT,
                last_risk_score INTEGER,
                last_checked    TEXT,
                alert_count     INTEGER DEFAULT 0,
                status          TEXT DEFAULT 'active'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                username   TEXT,
                platform   TEXT,
                alert_type TEXT,
                message    TEXT,
                old_score  INTEGER,
                new_score  INTEGER,
                created_at TEXT
            )
        """)
        conn.commit()


def add_monitored_account(username, platform):
    try:
        with _conn() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO monitored_accounts (username, platform, last_checked)
                VALUES (?, ?, ?)
            """, (username, platform, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
            return True
    except Exception:
        return False


def remove_monitored_account(username):
    with _conn() as conn:
        conn.execute("DELETE FROM monitored_accounts WHERE username = ?", (username,))
        conn.commit()


def get_monitored_accounts():
    with _conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM monitored_accounts ORDER BY username"
        ).fetchall()]


def save_alert(username, platform, alert_type, message, old_score, new_score):
    with _conn() as conn:
        conn.execute("""
            INSERT INTO alerts (username, platform, alert_type, message, old_score, new_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (username, platform, alert_type, message, old_score, new_score,
              datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.execute("""
            UPDATE monitored_accounts SET alert_count = alert_count + 1, last_checked = ?
            WHERE username = ?
        """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), username))
        conn.commit()


def get_alerts(limit=20):
    with _conn() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()]


def update_monitored_score(username, new_score):
    with _conn() as conn:
        conn.execute("""
            UPDATE monitored_accounts SET last_risk_score = ?, last_checked = ?
            WHERE username = ?
        """, (new_score, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), username))
        conn.commit()


init_db()
init_monitoring()

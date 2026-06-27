"""
auth_db.py — User authentication database
Stores hashed passwords only; plain-text passwords never touch disk.
"""

import sqlite3
from pathlib import Path

AUTH_DB = "auth.db"


def _conn():
    c = sqlite3.connect(AUTH_DB)
    c.row_factory = sqlite3.Row
    return c


def init_auth_db():
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    UNIQUE NOT NULL,
                password_hash TEXT    NOT NULL,
                created_at    TEXT    DEFAULT (datetime('now'))
            )
        """)
        conn.commit()


def create_user(username: str, password_hash: str) -> int | None:
    """Insert new user. Returns new row id, or None if username taken."""
    try:
        with _conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash),
            )
            conn.commit()
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_user_by_username(username: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        return dict(row) if row else None

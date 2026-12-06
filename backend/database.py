"""Simple SQLite helper to store and read Guardian prediction history."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "guardian.db"


@contextlib.contextmanager
def _connect(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open SQLite connection, commit/rollback safely, and always close."""
    conn = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the prediction_history table if it does not exist."""
    is_memory = str(db_path) == ":memory:"
    if not is_memory:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        if not is_memory:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                activity TEXT NOT NULL,
                confidence REAL NOT NULL,
                fall_detected INTEGER NOT NULL,
                fall_probability REAL NOT NULL,
                is_alert_event INTEGER NOT NULL DEFAULT 0,
                mode TEXT NOT NULL
            )
            """
        )


def log_prediction(
    *,
    timestamp: str,
    activity: str,
    confidence: float,
    fall_detected: bool,
    fall_probability: float,
    is_alert_event: bool,
    mode: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Save one prediction row and return its new ID."""
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history
                (timestamp, activity, confidence, fall_detected, fall_probability, is_alert_event, mode)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                activity,
                float(confidence),
                1 if fall_detected else 0,
                float(fall_probability),
                1 if is_alert_event else 0,
                mode,
            ),
        )
        return int(cur.lastrowid)


def get_recent_history(
    limit: int = 50, db_path: Path | str = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Fetch the newest prediction rows (newest first)."""
    safe_limit = max(1, min(int(limit), 500))
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, activity, confidence, fall_detected,
                   fall_probability, is_alert_event, mode
            FROM prediction_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    return [
        {
            "id": int(r["id"]),
            "timestamp": r["timestamp"],
            "activity": r["activity"],
            "confidence": float(r["confidence"]),
            "fall_detected": bool(r["fall_detected"]),
            "fall_probability": float(r["fall_probability"]),
            "is_alert_event": bool(r["is_alert_event"]),
            "mode": r["mode"],
            "simulated": r["mode"] == "DEMO",
        }
        for r in rows
    ]


def clear_history(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Delete all rows from prediction_history."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM prediction_history")

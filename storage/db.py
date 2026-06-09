"""
Database access layer for fraud decisions.

Thread-safe SQLite operations for storing scored transactions,
analyst feedback, and querying decision history.

Usage:
    from storage.db import init_db, save_decision, get_recent_decisions
"""

import json
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

_local = threading.local()


def _get_db_path() -> str:
    return os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "fraud_decisions.db"))


def get_connection() -> sqlite3.Connection:
    """Get a thread-local SQLite connection."""
    if not hasattr(_local, "conn") or _local.conn is None:
        db_path = _get_db_path()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        _local.conn = sqlite3.connect(db_path)
        _local.conn.row_factory = sqlite3.Row
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA busy_timeout=5000")
    return _local.conn


def init_db():
    """Create tables from schema.sql if they don't exist."""
    conn = get_connection()
    schema_sql = SCHEMA_PATH.read_text()
    conn.executescript(schema_sql)
    conn.commit()
    logger.info(f"Database initialized at {_get_db_path()}")


def save_decision(
    transaction_id: str,
    time_val: float,
    amount: float,
    features: dict,
    fraud_score: float,
    decision: str,
    top_features: list[dict],
    true_label: int | None = None,
    enqueue_time: str | None = None,
    score_time: str | None = None,
) -> None:
    """Save a scored transaction to the database."""
    conn = get_connection()
    persist_time = datetime.utcnow().isoformat()

    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO transactions
                (transaction_id, time_val, amount, features_json,
                 fraud_score, decision, top_features_json, true_label,
                 enqueue_time, score_time, persist_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transaction_id,
                time_val,
                amount,
                json.dumps(features),
                fraud_score,
                decision,
                json.dumps(top_features),
                true_label,
                enqueue_time,
                score_time,
                persist_time,
            ),
        )
        conn.commit()
    except sqlite3.Error as e:
        logger.error(f"Failed to save decision for {transaction_id}: {e}")
        raise


def get_recent_decisions(
    limit: int = 50,
    decision_filter: str | None = None,
    minutes_window: int | None = None,
) -> list[dict]:
    """
    Get recent scored transactions.

    Args:
        limit: Max number of results
        decision_filter: Filter by decision (LEGIT/REVIEW/BLOCK) or None for all
        minutes_window: Only return results from last N minutes

    Returns:
        List of transaction dicts, most recent first
    """
    conn = get_connection()
    query = "SELECT * FROM transactions WHERE 1=1"
    params: list = []

    if decision_filter and decision_filter != "ALL":
        query += " AND decision = ?"
        params.append(decision_filter)

    if minutes_window:
        query += " AND created_at >= datetime('now', ?)"
        params.append(f"-{minutes_window} minutes")

    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)

    rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_transaction(transaction_id: str) -> dict | None:
    """Get a single transaction by ID."""
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM transactions WHERE transaction_id = ?",
        (transaction_id,),
    ).fetchone()
    return dict(row) if row else None


def update_analyst_feedback(
    transaction_id: str,
    analyst_override: str | None = None,
    analyst_notes: str | None = None,
) -> bool:
    """Update analyst feedback for a transaction."""
    conn = get_connection()
    result = conn.execute(
        """
        UPDATE transactions
        SET analyst_override = COALESCE(?, analyst_override),
            analyst_notes = COALESCE(?, analyst_notes)
        WHERE transaction_id = ?
        """,
        (analyst_override, analyst_notes, transaction_id),
    )
    conn.commit()
    updated = result.rowcount > 0
    if updated:
        logger.info(f"Updated analyst feedback for {transaction_id}")
    return updated


def update_explanation(transaction_id: str, explanation: str) -> bool:
    """Store LLM explanation for a transaction."""
    conn = get_connection()
    result = conn.execute(
        "UPDATE transactions SET explanation = ? WHERE transaction_id = ?",
        (explanation, transaction_id),
    )
    conn.commit()
    return result.rowcount > 0


def get_suspicious_without_explanation(limit: int = 10) -> list[dict]:
    """Get suspicious transactions that haven't been explained yet."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT * FROM transactions
        WHERE decision IN ('REVIEW', 'BLOCK')
          AND explanation IS NULL
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_stats() -> dict:
    """Get summary statistics for the dashboard."""
    conn = get_connection()

    total = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    by_decision = conn.execute(
        "SELECT decision, COUNT(*) as cnt FROM transactions GROUP BY decision"
    ).fetchall()

    return {
        "total_transactions": total,
        "by_decision": {row["decision"]: row["cnt"] for row in by_decision},
    }

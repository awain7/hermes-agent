"""Time-stamped usage rows, so a report can count what was SPENT in a window (fork patch, awain7/hermes-agent).

``session_model_usage`` accumulates one row per (session, route, task), and a gateway chat stays one session for
months, so a report bounded on ``sessions.started_at`` drops everything a long chat spent recently. Every delta
``_record_model_usage`` folds in is also appended here with the time it was booked.

The table is created on its first write, outside the versioned schema, so an upstream schema bump never meets
it; readers probe for it (``exists``) and report nothing from it until it is there. It has no foreign key: a
deleted session's rows stay behind like spent money, and readers join ``sessions`` for anything per-session.
"""

from __future__ import annotations

import sqlite3

TABLE = "fork_usage_ledger"
# The ``session_model_usage`` upsert's values, first_seen/last_seen replaced by the one booking time in front.
COLUMNS = ("recorded_at", "session_id", "model", "billing_provider", "billing_base_url", "billing_mode", "task",
           "api_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
           "reasoning_tokens", "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source")
_DDL = (
    f"CREATE TABLE IF NOT EXISTS {TABLE} ("
    "recorded_at REAL NOT NULL, session_id TEXT NOT NULL, model TEXT NOT NULL, billing_provider TEXT NOT NULL,"
    " billing_base_url TEXT NOT NULL, billing_mode TEXT NOT NULL, task TEXT NOT NULL,"
    " api_call_count INTEGER NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,"
    " cache_read_tokens INTEGER NOT NULL, cache_write_tokens INTEGER NOT NULL, reasoning_tokens INTEGER NOT NULL,"
    " estimated_cost_usd REAL NOT NULL, actual_cost_usd REAL NOT NULL, cost_status TEXT, cost_source TEXT)",
    f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_recorded ON {TABLE}(recorded_at)",
)
_INSERT = f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"


def append_usage(conn: sqlite3.Connection, values: tuple) -> None:
    """Append one booked delta (``COLUMNS`` order) inside the caller's write transaction."""
    for statement in _DDL:
        conn.execute(statement)
    conn.execute(_INSERT, values)


def exists(conn: sqlite3.Connection) -> bool:
    """Whether a usage write has created the ledger in this store yet."""
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (TABLE,)).fetchone() is not None

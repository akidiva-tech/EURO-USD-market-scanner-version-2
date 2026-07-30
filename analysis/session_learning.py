from __future__ import annotations

import sqlite3
from pathlib import Path

import config
from db.database import get_connection


def session_learning_stats(
    lookback_days: int = 30,
    db_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, float | None], dict[str, int]]:
    """
    Return (confidence_multipliers, win_rate_pct_by_session, completed_counts).
    Multiplier adjusts only when completed_count >= MIN_LEARNING_PREDICTIONS.
    """
    from datetime import datetime, timedelta

    from analysis.utils import EAT

    cutoff = (datetime.now(EAT).date() - timedelta(days=lookback_days)).isoformat()
    with get_connection(db_path) as conn:
        rows = _load_evaluated_snapshots(conn, cutoff)

    by_session: dict[str, list[str]] = {}
    for row in rows:
        session_id = row["session_id"] or _session_from_slot(row["slot"])
        if session_id not in by_session:
            by_session[session_id] = []
        result = row.get("outcome_result")
        if result in {"passed", "failed"} and row["final_action"] in {"BUY", "SELL"}:
            by_session[session_id].append(result)

    multipliers: dict[str, float] = {}
    win_rates: dict[str, float | None] = {}
    completed_counts: dict[str, int] = {}
    for session_id in ("A", "B", "C", "D", "E", "F"):
        results = by_session.get(session_id, [])
        completed_counts[session_id] = len(results)
        if not results:
            multipliers[session_id] = 1.0
            win_rates[session_id] = None
            continue
        passed = sum(1 for r in results if r == "passed")
        rate = passed / len(results) * 100
        win_rates[session_id] = round(rate, 1)
        if len(results) < config.MIN_LEARNING_PREDICTIONS:
            multipliers[session_id] = 1.0
        elif rate < 45:
            multipliers[session_id] = 0.85
        elif rate > 60:
            multipliers[session_id] = 1.05
        else:
            multipliers[session_id] = 1.0

    return multipliers, win_rates, completed_counts


def _session_from_slot(slot: str) -> str:
    from analysis.sessions import session_for_hour

    hour = int(slot.split(":")[0])
    session = session_for_hour(hour)
    return session.id if session else "D"


def _load_evaluated_snapshots(conn: sqlite3.Connection, cutoff: str) -> list[dict]:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_snapshots)")}
    outcome_col = "outcome_result" if "outcome_result" in columns else None
    session_col = "session_id" if "session_id" in columns else None

    select_outcome = "ps.outcome_result" if outcome_col else "NULL AS outcome_result"
    select_session = "ps.session_id" if session_col else "NULL AS session_id"

    rows = conn.execute(
        f"""
        SELECT ps.slot, ps.final_action, ps.setup_action,
               {select_session}, {select_outcome},
               pr.report_date
        FROM prediction_snapshots ps
        JOIN prediction_runs pr ON pr.id = ps.run_id
        WHERE pr.report_date >= ?
        ORDER BY pr.report_date DESC, ps.slot ASC
        """,
        (cutoff,),
    ).fetchall()

    return [dict(row) for row in rows]

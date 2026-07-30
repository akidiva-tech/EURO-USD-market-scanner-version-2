from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import config


def _infer_bias_from_action(setup_action: str | None) -> str:
    action = (setup_action or "").strip().upper()
    if action == "BUY":
        return "bullish"
    if action == "SELL":
        return "bearish"
    return "sideways"


def _normalize_bias(weekday_bias: str | None) -> str:
    bias = (weekday_bias or "sideways").strip().lower()
    if bias not in {"bullish", "bearish", "sideways"}:
        return "sideways"
    return bias


def _bias_label(weekday_bias: str | None, report_date: str) -> str:
    from datetime import date

    weekday = date.fromisoformat(report_date).strftime("%A")
    return f"{_normalize_bias(weekday_bias)} {weekday}"


def _resolve_weekday_bias(row) -> str:
    stored = row["weekday_bias"] if "weekday_bias" in row.keys() else None
    if stored and str(stored).strip():
        return _normalize_bias(stored)
    return _infer_bias_from_action(row["setup_action"])


def _trend_label(row) -> str:
    from datetime import date

    weekday = date.fromisoformat(row["report_date"]).strftime("%A")
    weekday_bias = _resolve_weekday_bias(row)
    live_bias = _normalize_bias(row["live_bias"]) if row["live_bias"] else ""
    micro_bias = _normalize_bias(row["micro_bias"]) if row["micro_bias"] else ""
    parts = [f"{weekday_bias} {weekday}"]
    if live_bias:
        parts.append(f"live {live_bias}")
    if micro_bias:
        parts.append(f"micro {micro_bias}")
    return " · ".join(parts)


def _direction_label(
    setup_action: str | None,
    weekday_bias: str | None,
    report_date: str,
) -> str:
    from datetime import date

    weekday = date.fromisoformat(report_date).strftime("%A")
    bias = _normalize_bias(weekday_bias)
    pattern = f"{bias} {weekday}"
    action = (setup_action or "OBSERVE").strip() or "OBSERVE"
    if action in {"BUY", "SELL"}:
        return f"{action} · {pattern}"
    return pattern


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    with get_connection(db_path) as conn:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        _migrate_prediction_feedback(conn)
        _migrate_prediction_snapshots(conn)


def _migrate_prediction_snapshots(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_snapshots)")}
    if not columns:
        return
    for column, ddl in (
        ("session_id", "ALTER TABLE prediction_snapshots ADD COLUMN session_id TEXT"),
        ("buy_score", "ALTER TABLE prediction_snapshots ADD COLUMN buy_score REAL"),
        ("sell_score", "ALTER TABLE prediction_snapshots ADD COLUMN sell_score REAL"),
        ("sample_count", "ALTER TABLE prediction_snapshots ADD COLUMN sample_count INTEGER"),
        ("outcome_result", "ALTER TABLE prediction_snapshots ADD COLUMN outcome_result TEXT"),
        ("pct_gain", "ALTER TABLE prediction_snapshots ADD COLUMN pct_gain REAL"),
        ("mfe_pips", "ALTER TABLE prediction_snapshots ADD COLUMN mfe_pips REAL"),
        ("mae_pips", "ALTER TABLE prediction_snapshots ADD COLUMN mae_pips REAL"),
        ("confirmation_mode", "ALTER TABLE prediction_snapshots ADD COLUMN confirmation_mode TEXT"),
    ):
        if column not in columns:
            conn.execute(ddl)
            conn.commit()


def _migrate_prediction_feedback(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_feedback)")}
    if columns and "system_confirmed" not in columns:
        conn.execute(
            "ALTER TABLE prediction_feedback ADD COLUMN system_confirmed INTEGER NOT NULL DEFAULT 0"
        )
        conn.commit()
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_feedback)")}
    if columns and "weekday_bias" not in columns:
        conn.execute("ALTER TABLE prediction_feedback ADD COLUMN weekday_bias TEXT")
        conn.commit()
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_feedback)")}
    for column in ("live_bias", "micro_bias"):
        if columns and column not in columns:
            conn.execute(f"ALTER TABLE prediction_feedback ADD COLUMN {column} TEXT")
            conn.commit()
    conn.execute(
        """
        UPDATE prediction_feedback
        SET weekday_bias = CASE
            WHEN setup_action = 'BUY' THEN 'bullish'
            WHEN setup_action = 'SELL' THEN 'bearish'
            ELSE 'sideways'
        END
        WHERE weekday_bias IS NULL OR TRIM(weekday_bias) = ''
        """
    )
    conn.commit()


def upsert_candles(rows: Iterable[dict], db_path: Path | None = None) -> int:
    fetched_at = datetime.now(timezone.utc).isoformat()
    inserted = 0
    with get_connection(db_path) as conn:
        for row in rows:
            cursor = conn.execute(
                """
                INSERT INTO candles (
                    time_utc, time_eat, session_date, open, high, low, close,
                    volume, complete, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(time_utc) DO UPDATE SET
                    time_eat = excluded.time_eat,
                    session_date = excluded.session_date,
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume,
                    complete = excluded.complete,
                    fetched_at = excluded.fetched_at
                """,
                (
                    row["time_utc"],
                    row["time_eat"],
                    row["session_date"],
                    row["open"],
                    row["high"],
                    row["low"],
                    row["close"],
                    row.get("volume"),
                    1 if row.get("complete", True) else 0,
                    fetched_at,
                ),
            )
            inserted += cursor.rowcount
        conn.commit()
    return inserted


def log_fetch(status: str, candles_added: int, message: str = "", db_path: Path | None = None) -> None:
    fetched_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO fetch_log (fetched_at, candles_added, status, message)
            VALUES (?, ?, ?, ?)
            """,
            (fetched_at, candles_added, status, message),
        )
        conn.commit()


def load_session_candles(days: int | None = None, db_path: Path | None = None):
    import pandas as pd

    from analysis.history import load_history_days
    from analysis.utils import EAT

    window_days = days or load_history_days()
    cutoff = (datetime.now(EAT).date() - timedelta(days=window_days)).isoformat()
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT time_utc, time_eat, session_date, open, high, low, close, volume, complete
            FROM candles
            WHERE session_date >= ?
            ORDER BY time_utc
            """,
            conn,
            params=(cutoff,),
        )
    if df.empty:
        return df

    df["time_eat"] = pd.to_datetime(df["time_eat"])
    df["session_date"] = pd.to_datetime(df["session_date"]).dt.date
    return df


def latest_candle_time_eat(db_path: Path | None = None) -> datetime | None:
    from analysis.utils import EAT

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT MAX(time_eat) AS latest FROM candles WHERE complete = 1"
        ).fetchone()
    if not row or not row["latest"]:
        return None
    return datetime.fromisoformat(row["latest"]).replace(tzinfo=EAT)


def candle_coverage_start_eat(db_path: Path | None = None) -> datetime | None:
    from analysis.utils import EAT

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT MIN(time_eat) AS earliest FROM candles WHERE complete = 1"
        ).fetchone()
    if not row or not row["earliest"]:
        return None
    return datetime.fromisoformat(row["earliest"]).replace(tzinfo=EAT)


def list_session_dates(days: int | None = None, db_path: Path | None = None) -> list[str]:
    from analysis.utils import EAT

    window_days = days or config.ANALYSIS_DAYS
    cutoff = (datetime.now(EAT).date() - timedelta(days=window_days)).isoformat()
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT session_date
            FROM candles
            WHERE session_date >= ?
            ORDER BY session_date DESC
            """,
            (cutoff,),
        ).fetchall()
    return [row["session_date"] for row in rows]


def save_prediction_feedback(
    report_date: str,
    slot: str,
    study_window: str,
    user_result: str,
    setup_action: str = "",
    final_action: str = "",
    weekday_bias: str = "",
    live_bias: str = "",
    micro_bias: str = "",
    system_confirmed: bool = False,
    db_path: Path | None = None,
) -> None:
    if user_result not in {"passed", "failed"}:
        raise ValueError("user_result must be 'passed' or 'failed'")

    recorded_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_feedback (
                report_date, slot, study_window, setup_action, final_action,
                weekday_bias, live_bias, micro_bias, system_confirmed, user_result, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_date, slot, study_window) DO UPDATE SET
                setup_action = excluded.setup_action,
                final_action = excluded.final_action,
                weekday_bias = excluded.weekday_bias,
                live_bias = excluded.live_bias,
                micro_bias = excluded.micro_bias,
                system_confirmed = excluded.system_confirmed,
                user_result = excluded.user_result,
                recorded_at = excluded.recorded_at
            """,
            (
                report_date,
                slot,
                study_window,
                setup_action,
                final_action,
                _normalize_bias(weekday_bias) if weekday_bias else _infer_bias_from_action(setup_action),
                _normalize_bias(live_bias) if live_bias else "",
                _normalize_bias(micro_bias) if micro_bias else "",
                1 if system_confirmed else 0,
                user_result,
                recorded_at,
            ),
        )
        conn.commit()


def _feedback_row_dict(row) -> dict:
    weekday_bias = _resolve_weekday_bias(row)
    live_bias = _normalize_bias(row["live_bias"]) if row["live_bias"] else ""
    micro_bias = _normalize_bias(row["micro_bias"]) if row["micro_bias"] else ""
    return {
        "report_date": row["report_date"],
        "slot": row["slot"],
        "study_window": row["study_window"],
        "setup_action": row["setup_action"],
        "final_action": row["final_action"],
        "weekday_bias": weekday_bias,
        "live_bias": live_bias,
        "micro_bias": micro_bias,
        "bias_label": _bias_label(weekday_bias, row["report_date"]),
        "trend_label": _trend_label(row),
        "direction_label": _direction_label(
            row["setup_action"],
            weekday_bias,
            row["report_date"],
        ),
        "system_confirmed": bool(row["system_confirmed"]),
        "user_result": row["user_result"],
        "recorded_at": row["recorded_at"],
    }


def delete_prediction_feedback(
    report_date: str,
    slot: str,
    study_window: str,
    db_path: Path | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            DELETE FROM prediction_feedback
            WHERE report_date = ? AND slot = ? AND study_window = ?
            """,
            (report_date, slot, study_window),
        )
        conn.commit()


def load_prediction_feedback(
    report_date: str,
    study_window: str,
    db_path: Path | None = None,
) -> dict[str, dict]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT slot, user_result, setup_action, final_action, weekday_bias,
                   system_confirmed, recorded_at
            FROM prediction_feedback
            WHERE report_date = ? AND study_window = ?
            """,
            (report_date, study_window),
        ).fetchall()
    return {
        row["slot"]: {
            "result": row["user_result"],
            "setup_action": row["setup_action"],
            "final_action": row["final_action"],
            "weekday_bias": row["weekday_bias"] or "",
            "system_confirmed": bool(row["system_confirmed"]),
            "recorded_at": row["recorded_at"],
        }
        for row in rows
    }


def list_marked_feedback_report(
    report_date: str | None = None,
    study_window: str | None = None,
    confirmed: str = "all",
    bias: str = "all",
    db_path: Path | None = None,
) -> list[dict]:
    query = """
        SELECT report_date, slot, study_window, setup_action, final_action, weekday_bias,
               live_bias, micro_bias, system_confirmed, user_result, recorded_at
        FROM prediction_feedback
        WHERE 1 = 1
    """
    params: list[object] = []
    if report_date:
        query += " AND report_date = ?"
        params.append(report_date)
    if study_window:
        query += " AND study_window = ?"
        params.append(study_window)
    if confirmed == "confirmed":
        query += " AND system_confirmed = 1"
    elif confirmed == "not_confirmed":
        query += " AND system_confirmed = 0"
    if bias in {"bullish", "bearish", "sideways"}:
        query += """
            AND (
                LOWER(COALESCE(
                    NULLIF(TRIM(weekday_bias), ''),
                    CASE setup_action
                        WHEN 'BUY' THEN 'bullish'
                        WHEN 'SELL' THEN 'bearish'
                        ELSE 'sideways'
                    END
                )) = ?
                OR LOWER(COALESCE(live_bias, '')) = ?
                OR LOWER(COALESCE(micro_bias, '')) = ?
            )
        """
        params.extend([bias, bias, bias])
    query += " ORDER BY report_date DESC, slot ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    return [_feedback_row_dict(row) for row in rows]


def summarize_marked_feedback(items: list[dict]) -> dict:
    user_passed = sum(1 for item in items if item["user_result"] == "passed")
    user_failed = sum(1 for item in items if item["user_result"] == "failed")
    confirmed = [item for item in items if item["system_confirmed"]]
    not_confirmed = [item for item in items if not item["system_confirmed"]]
    return {
        "total": len(items),
        "user_passed": user_passed,
        "user_failed": user_failed,
        "confirmed_total": len(confirmed),
        "confirmed_user_passed": sum(1 for item in confirmed if item["user_result"] == "passed"),
        "confirmed_user_failed": sum(1 for item in confirmed if item["user_result"] == "failed"),
        "not_confirmed_total": len(not_confirmed),
        "not_confirmed_user_passed": sum(
            1 for item in not_confirmed if item["user_result"] == "passed"
        ),
        "not_confirmed_user_failed": sum(
            1 for item in not_confirmed if item["user_result"] == "failed"
        ),
    }


def save_prediction_run(
    report_date: str,
    study_window: str,
    settings: dict,
    predictions: list[dict],
    db_path: Path | None = None,
) -> int | None:
    if not predictions:
        return None

    from analysis.utils import EAT

    run_at = datetime.now(EAT).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_runs (report_date, study_window, run_at, settings_json)
            VALUES (?, ?, ?, ?)
            """,
            (report_date, study_window, run_at, json.dumps(settings)),
        )
        run_id = int(cursor.lastrowid)
        for prediction in predictions:
            conn.execute(
                """
                INSERT INTO prediction_snapshots (
                    run_id, slot, setup_action, final_action,
                    stake_minutes, confidence, system_confirmed,
                    session_id, buy_score, sell_score, sample_count,
                    confirmation_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    prediction["slot"],
                    prediction.get("setup_action") or prediction.get("final_action") or "OBSERVE",
                    prediction.get("final_action") or "OBSERVE",
                    int(prediction.get("stake_minutes") or 10),
                    int(prediction.get("confidence") or 0),
                    1 if prediction.get("confirmation", {}).get("passed") else 0,
                    prediction.get("session_id"),
                    prediction.get("buy_score"),
                    prediction.get("sell_score"),
                    prediction.get("sample_count"),
                    (prediction.get("confirmation") or {}).get("mode"),
                ),
            )
        conn.commit()
    return run_id


def get_first_run_snapshots(
    report_date: str,
    study_window: str,
    db_path: Path | None = None,
) -> tuple[dict | None, list[dict]]:
    with get_connection(db_path) as conn:
        run = conn.execute(
            """
            SELECT id, report_date, study_window, run_at, settings_json
            FROM prediction_runs
            WHERE report_date = ? AND study_window = ?
            ORDER BY run_at ASC
            LIMIT 1
            """,
            (report_date, study_window),
        ).fetchone()
        if run is None:
            return None, []

        rows = conn.execute(
            """
            SELECT slot, setup_action, final_action, stake_minutes, confidence,
                   system_confirmed, session_id, buy_score, sell_score, sample_count,
                   outcome_result, pct_gain, mfe_pips, mae_pips
            FROM prediction_snapshots
            WHERE run_id = ?
            ORDER BY slot ASC
            """,
            (run["id"],),
        ).fetchall()

    run_info = {
        "id": run["id"],
        "report_date": run["report_date"],
        "study_window": run["study_window"],
        "run_at": run["run_at"],
        "settings": json.loads(run["settings_json"] or "{}"),
    }
    snapshots = []
    for row in rows:
        item = {
            "slot": row["slot"],
            "setup_action": row["setup_action"],
            "final_action": row["final_action"],
            "stake_minutes": row["stake_minutes"],
            "confidence": row["confidence"],
            "system_confirmed": bool(row["system_confirmed"]),
        }
        for field in (
            "session_id",
            "buy_score",
            "sell_score",
            "sample_count",
            "outcome_result",
            "pct_gain",
            "mfe_pips",
            "mae_pips",
        ):
            if field in row.keys():
                item[field] = row[field]
        snapshots.append(item)
    return run_info, snapshots


def update_snapshot_outcome(
    snapshot_id: int,
    outcome_result: str,
    pct_gain: float | None = None,
    mfe_pips: float | None = None,
    mae_pips: float | None = None,
    db_path: Path | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE prediction_snapshots
            SET outcome_result = ?, pct_gain = ?, mfe_pips = ?, mae_pips = ?
            WHERE id = ?
            """,
            (outcome_result, pct_gain, mfe_pips, mae_pips, snapshot_id),
        )
        conn.commit()


def count_prediction_runs(
    report_date: str,
    study_window: str,
    db_path: Path | None = None,
) -> int:
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS total
            FROM prediction_runs
            WHERE report_date = ? AND study_window = ?
            """,
            (report_date, study_window),
        ).fetchone()
    return int(row["total"]) if row else 0

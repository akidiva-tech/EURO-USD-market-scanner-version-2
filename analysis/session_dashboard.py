from __future__ import annotations

from datetime import datetime, timedelta

import config
from analysis.live_outcomes import evaluate_snapshots
from analysis.session_analytics import build_all_session_profiles
from analysis.session_learning import session_learning_stats
from analysis.sessions import MARKET_SESSIONS, session_to_dict
from analysis.utils import EAT
from db.database import get_connection


def build_session_dashboard(
    df: pd.DataFrame,
    weekday: str | None = None,
    now_eat: datetime | None = None,
) -> dict:
    now_eat = now_eat or datetime.now(EAT)
    weekday = weekday or now_eat.strftime("%A")

    multipliers, win_rates, _ = session_learning_stats()
    profiles = build_all_session_profiles(df, weekday, multipliers, win_rates)

    daily = _daily_stats(now_eat)
    weekly = _weekly_stats(now_eat, profiles)
    monthly = _monthly_stats(now_eat)

    return {
        "generated_at": now_eat.strftime("%Y-%m-%d %H:%M:%S EAT"),
        "weekday": weekday,
        "sessions": [profiles[s.id].to_dict() for s in MARKET_SESSIONS],
        "session_catalog": [session_to_dict(s) for s in MARKET_SESSIONS],
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
    }


def _daily_stats(now_eat: datetime) -> dict:
    today = now_eat.date().isoformat()
    items = _recent_outcomes(since_date=today)
    trades = [i for i in items if i.get("final_action") in {"BUY", "SELL"}]
    passed = sum(1 for i in trades if i.get("outcome_result") == "passed")
    failed = sum(1 for i in trades if i.get("outcome_result") == "failed")
    gains = [i["pct_gain"] for i in trades if i.get("pct_gain") is not None]
    decided = passed + failed
    return {
        "date": today,
        "suggested": len(trades),
        "evaluated": decided,
        "passed": passed,
        "failed": failed,
        "win_rate_pct": round(passed / decided * 100, 1) if decided else None,
        "avg_gain_pct": round(sum(gains) / len(gains), 4) if gains else None,
    }


def _weekly_stats(now_eat: datetime, profiles: dict) -> dict:
    since = (now_eat.date() - timedelta(days=7)).isoformat()
    items = _recent_outcomes(since_date=since)
    by_session: dict[str, list[dict]] = {s.id: [] for s in MARKET_SESSIONS}
    for item in items:
        sid = item.get("session_id") or "D"
        if sid in by_session:
            by_session[sid].append(item)

    session_scores: list[tuple[str, float | None]] = []
    for sid, group in by_session.items():
        trades = [g for g in group if g.get("final_action") in {"BUY", "SELL"}]
        decided = [g for g in trades if g.get("outcome_result") in {"passed", "failed"}]
        if not decided:
            session_scores.append((sid, None))
            continue
        rate = sum(1 for g in decided if g["outcome_result"] == "passed") / len(decided) * 100
        session_scores.append((sid, rate))

    rated = [(sid, rate) for sid, rate in session_scores if rate is not None]
    best = max(rated, key=lambda x: x[1])[0] if rated else None
    worst = min(rated, key=lambda x: x[1])[0] if rated else None

    weekday_counts: dict[str, int] = {}
    for item in items:
        if item.get("outcome_result") == "passed":
            wd = item.get("weekday") or weekday_from_date(item.get("report_date", ""))
            weekday_counts[wd] = weekday_counts.get(wd, 0) + 1

    best_weekday = max(weekday_counts, key=weekday_counts.get) if weekday_counts else None

    return {
        "since": since,
        "best_session_id": best,
        "best_session_label": profiles[best].ui_label if best and best in profiles else None,
        "weakest_session_id": worst,
        "weakest_session_label": profiles[worst].ui_label if worst and worst in profiles else None,
        "best_weekday": best_weekday,
        "by_session": {
            sid: {
                "trades": len([g for g in group if g.get("final_action") in {"BUY", "SELL"}]),
                "win_rate_pct": next((r for s, r in session_scores if s == sid), None),
            }
            for sid, group in by_session.items()
        },
    }


def _monthly_stats(now_eat: datetime) -> dict:
    since = (now_eat.date() - timedelta(days=30)).isoformat()
    items = _recent_outcomes(since_date=since)
    trades = [i for i in items if i.get("final_action") in {"BUY", "SELL"}]
    decided = [i for i in trades if i.get("outcome_result") in {"passed", "failed"}]
    passed = sum(1 for i in decided if i["outcome_result"] == "passed")
    avg_conf = [
        i["confidence"]
        for i in trades
        if i.get("confidence") is not None
    ]
    return {
        "since": since,
        "total_trades": len(trades),
        "evaluated": len(decided),
        "win_rate_pct": round(passed / len(decided) * 100, 1) if decided else None,
        "avg_confidence": round(sum(avg_conf) / len(avg_conf), 1) if avg_conf else None,
        "note": (
            "Confidence calibration compares suggested confidence to actual pass rate per session."
        ),
    }


def _recent_outcomes(since_date: str) -> list[dict]:
    with get_connection() as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_snapshots)")}
        has_session = "session_id" in columns
        has_outcome = "outcome_result" in columns
        session_sel = "ps.session_id" if has_session else "NULL AS session_id"
        outcome_sel = "ps.outcome_result" if has_outcome else "NULL AS outcome_result"
        pct_sel = "ps.pct_gain" if "pct_gain" in columns else "NULL AS pct_gain"
        mfe_sel = "ps.mfe_pips" if "mfe_pips" in columns else "NULL AS mfe_pips"
        mae_sel = "ps.mae_pips" if "mae_pips" in columns else "NULL AS mae_pips"

        rows = conn.execute(
            f"""
            SELECT ps.slot, ps.final_action, ps.setup_action, ps.confidence,
                   {session_sel}, {outcome_sel}, {pct_sel}, {mfe_sel}, {mae_sel},
                   pr.report_date
            FROM prediction_snapshots ps
            JOIN prediction_runs pr ON pr.id = ps.run_id
            WHERE pr.report_date >= ?
            """,
            (since_date,),
        ).fetchall()

    return [dict(row) for row in rows]


def weekday_from_date(report_date: str) -> str:
    if not report_date:
        return ""
    return datetime.fromisoformat(report_date).strftime("%A")


def backfill_snapshot_outcomes(
    df: pd.DataFrame,
    since_date: str | None = None,
    now_eat: datetime | None = None,
) -> int:
    """Evaluate and persist outcomes for snapshots missing results."""
    from db.database import update_snapshot_outcome

    now_eat = now_eat or datetime.now(EAT)
    since_date = since_date or (now_eat.date() - timedelta(days=30)).isoformat()
    updated = 0

    with get_connection() as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(prediction_snapshots)")}
        if "outcome_result" not in columns:
            return 0

        rows = conn.execute(
            """
            SELECT ps.id, ps.slot, ps.final_action, ps.stake_minutes,
                   ps.session_id, pr.report_date
            FROM prediction_snapshots ps
            JOIN prediction_runs pr ON pr.id = ps.run_id
            WHERE pr.report_date >= ?
              AND (ps.outcome_result IS NULL OR ps.outcome_result = '')
            """,
            (since_date,),
        ).fetchall()

    for row in rows:
        snapshots = [{
            "slot": row["slot"],
            "final_action": row["final_action"],
            "stake_minutes": row["stake_minutes"],
        }]
        evaluated = evaluate_snapshots(row["report_date"], snapshots, df, now_eat=now_eat)
        if not evaluated:
            continue
        item = evaluated[0]
        if item["result"] in {"pending", "in_progress"}:
            continue
        update_snapshot_outcome(
            snapshot_id=row["id"],
            outcome_result=item["result"],
            pct_gain=item.get("pct_gain"),
            mfe_pips=item.get("mfe_pips"),
            mae_pips=item.get("mae_pips"),
        )
        updated += 1

    return updated

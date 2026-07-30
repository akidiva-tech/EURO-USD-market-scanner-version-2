from __future__ import annotations

from datetime import datetime

import pandas as pd

import config
from analysis.live_outcomes import evaluate_snapshots
from analysis.utils import EAT
from db.database import count_prediction_runs, get_first_run_snapshots


def _format_run_at(run_at: str) -> str:
    dt = datetime.fromisoformat(run_at)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=EAT)
    else:
        dt = dt.astimezone(EAT)
    return dt.strftime("%Y-%m-%d %H:%M:%S EAT")


def _summarize(items: list[dict]) -> dict:
    evaluated = [
        item
        for item in items
        if item["result"] in {"passed", "failed", "inconclusive", "no_data"}
    ]
    trade_results = [item for item in evaluated if item["final_action"] in {"BUY", "SELL"}]
    passed = sum(1 for item in trade_results if item["result"] == "passed")
    failed = sum(1 for item in trade_results if item["result"] == "failed")
    inconclusive = sum(
        1
        for item in items
        if item["result"] in {"inconclusive", "no_data"}
        or item["final_action"] not in {"BUY", "SELL"}
    )
    pending = sum(1 for item in items if item["result"] in {"pending", "in_progress"})
    gains = [item["pct_gain"] for item in trade_results if item.get("pct_gain") is not None]
    decided = passed + failed
    return {
        "total": len(items),
        "evaluated": len(evaluated),
        "trade_count": len(trade_results),
        "passed": passed,
        "failed": failed,
        "inconclusive": inconclusive,
        "pending": pending,
        "pass_rate_pct": round(passed / decided * 100, 1) if decided else 0.0,
        "avg_gain_pct": round(sum(gains) / len(gains), 4) if gains else 0.0,
        "total_gain_pct": round(sum(gains), 4) if gains else 0.0,
    }


def build_live_recording_report(
    report_date: str,
    study_window: str,
    df: pd.DataFrame,
    now_eat: datetime | None = None,
) -> dict:
    now_eat = now_eat or datetime.now(EAT)
    run_info, snapshots = get_first_run_snapshots(report_date, study_window)
    run_count = count_prediction_runs(report_date, study_window)

    if not run_info or not snapshots:
        return {
            "report_date": report_date,
            "study_window": study_window,
            "timezone": config.SESSION_TZ,
            "run_at": None,
            "run_count": run_count,
            "summary": _summarize([]),
            "summary_text": "No recorded prediction run yet. Refresh once to start live tracking.",
            "items": [],
        }

    items = evaluate_snapshots(report_date, snapshots, df, now_eat=now_eat)
    summary = _summarize(items)
    summary_text = _summary_text(summary, run_info, run_count)

    return {
        "report_date": report_date,
        "study_window": study_window,
        "timezone": config.SESSION_TZ,
        "run_at": _format_run_at(run_info["run_at"]),
        "run_count": run_count,
        "summary": summary,
        "summary_text": summary_text,
        "items": items,
    }


def _summary_text(summary: dict, run_info: dict, run_count: int) -> str:
    if summary["total"] == 0:
        return "No snapshots recorded for this window."

    rerun_note = f" ({run_count} refresh{'es' if run_count != 1 else ''} today)" if run_count > 1 else ""
    decided = summary["passed"] + summary["failed"]
    if decided == 0:
        return (
            f"Recorded at {_format_run_at(run_info['run_at'])}{rerun_note}. "
            f"{summary['pending']} slot(s) still pending."
        )

    return (
        f"Recorded at {_format_run_at(run_info['run_at'])}{rerun_note}. "
        f"{summary['pass_rate_pct']}% pass on completed trades "
        f"({summary['passed']} pass / {summary['failed']} fail). "
        f"Avg gain {summary['avg_gain_pct']:+.4f}%. "
        f"{summary['pending']} pending, {summary['inconclusive']} inconclusive."
    )

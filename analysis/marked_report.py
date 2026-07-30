from __future__ import annotations

from datetime import date

import config
from db.database import list_marked_feedback_report, summarize_marked_feedback


def _pass_rate_pct(summary: dict) -> float:
    total = summary.get("total", 0)
    if not total:
        return 0.0
    return round(summary["user_passed"] / total * 100, 1)


def _weekday_label(report_day: str) -> str:
    return date.fromisoformat(report_day).strftime("%A")


def build_marked_report(
    report_date: str | None = None,
    study_window: str | None = None,
    confirmed: str = "all",
    bias: str = "all",
) -> dict:
    items = list_marked_feedback_report(
        report_date=report_date,
        study_window=study_window,
        confirmed=confirmed,
        bias=bias,
    )
    summary = summarize_marked_feedback(items)
    summary["pass_rate_pct"] = _pass_rate_pct(summary)
    summary_text = _summary_text(summary, confirmed)
    return {
        "filter": {
            "report_date": report_date,
            "study_window": study_window,
            "confirmed": confirmed,
            "bias": bias,
        },
        "summary": summary,
        "summary_text": summary_text,
        "items": items,
    }


def build_marks_modal_report(confirmed: str = "all", bias: str = "all") -> dict:
    """Full 24-hour calendar-day report in the session timezone (all marked days)."""
    items = list_marked_feedback_report(confirmed=confirmed, bias=bias)
    overall = summarize_marked_feedback(items)
    overall["pass_rate_pct"] = _pass_rate_pct(overall)

    by_date: dict[str, list[dict]] = {}
    for item in items:
        by_date.setdefault(item["report_date"], []).append(item)

    days: list[dict] = []
    for report_day in sorted(by_date.keys(), reverse=True):
        day_items = sorted(by_date[report_day], key=lambda row: row["slot"])
        day_summary = summarize_marked_feedback(day_items)
        day_summary["pass_rate_pct"] = _pass_rate_pct(day_summary)
        days.append(
            {
                "report_date": report_day,
                "weekday": _weekday_label(report_day),
                "label": f"{_weekday_label(report_day)} {report_day}",
                "summary": day_summary,
                "items": day_items,
            }
        )

    return {
        "timezone": config.SESSION_TZ,
        "timezone_label": "East Africa Time (EAT)",
        "period": "24-hour calendar days",
        "filter": {"confirmed": confirmed, "bias": bias},
        "overall": overall,
        "overall_text": _overall_text(overall),
        "days": days,
    }


def _overall_text(summary: dict) -> str:
    if summary["total"] == 0:
        return "No marks recorded yet."
    return (
        f"{summary['pass_rate_pct']}% pass rate overall — "
        f"{summary['user_passed']} passed / {summary['user_failed']} failed "
        f"({summary['total']} marks)."
    )


def _summary_text(summary: dict, confirmed: str) -> str:
    if summary["total"] == 0:
        return "No marked predictions for this filter."

    rate = summary.get("pass_rate_pct", _pass_rate_pct(summary))
    if confirmed == "confirmed":
        return (
            f"{summary['total']} confirmed marks — "
            f"{rate}% pass ({summary['user_passed']} passed, {summary['user_failed']} failed)."
        )
    if confirmed == "not_confirmed":
        return (
            f"{summary['total']} not-confirmed marks — "
            f"{rate}% pass ({summary['user_passed']} passed, {summary['user_failed']} failed)."
        )
    return (
        f"{summary['total']} marks — {rate}% pass "
        f"({summary['user_passed']} passed / {summary['user_failed']} failed). "
        f"Confirmed: {summary['confirmed_user_passed']} pass / "
        f"{summary['confirmed_user_failed']} fail. "
        f"Not confirmed: {summary['not_confirmed_user_passed']} pass / "
        f"{summary['not_confirmed_user_failed']} fail."
    )

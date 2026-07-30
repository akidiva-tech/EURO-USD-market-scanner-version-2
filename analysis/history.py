from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

import config
from analysis.utils import EAT


def load_history_days() -> int:
    return max(
        config.ANALYSIS_DAYS,
        config.ANALYSIS_DAYS_90,
        config.ANALYSIS_DAYS_180,
    )


def weighted_weekday_stats(daily_df: pd.DataFrame, weekday: str) -> dict | None:
    """Blend weekday session stats across 7/30/90/180-day windows."""
    if daily_df.empty:
        return None

    work = daily_df[daily_df["weekday"] == weekday].copy()
    if work.empty:
        return None

    work["session_date"] = pd.to_datetime(work["session_date"])
    today = datetime.now(EAT).date()
    windows = (
        (config.RECENT_DAYS, config.HISTORY_WEIGHT_7D),
        (config.ANALYSIS_DAYS, config.HISTORY_WEIGHT_30D),
        (config.ANALYSIS_DAYS_90, config.HISTORY_WEIGHT_90D),
        (config.ANALYSIS_DAYS_180, config.HISTORY_WEIGHT_180D),
    )

    weighted_net = 0.0
    weighted_reversal = 0.0
    total_weight = 0.0
    total_sessions = 0

    for days, weight in windows:
        cutoff = today - timedelta(days=days)
        bucket = work[work["session_date"].dt.date >= cutoff]
        if bucket.empty:
            continue
        weighted_net += float(bucket["net_move_pips"].mean()) * weight
        weighted_reversal += float(bucket["reversal_after_3pm"].mean()) * weight
        total_weight += weight
        total_sessions = max(total_sessions, len(bucket))

    if total_weight <= 0:
        return None

    avg_net = weighted_net / total_weight
    if avg_net > 2:
        bias = "bullish"
    elif avg_net < -2:
        bias = "bearish"
    else:
        bias = "sideways"

    return {
        "bias": bias,
        "avg_net_move_pips": round(avg_net, 2),
        "reversal_rate": round(weighted_reversal / total_weight, 2),
        "sessions": total_sessions,
    }

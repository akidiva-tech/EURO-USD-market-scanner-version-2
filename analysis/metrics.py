from __future__ import annotations

from datetime import timedelta

import pandas as pd

from analysis.utils import (
    candle_body_pips,
    candle_direction,
    candle_range_pips,
    to_pips,
)


def analyze_daily_sessions(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["range_pips"] = work.apply(candle_range_pips, axis=1)
    work["body_pips"] = work.apply(candle_body_pips, axis=1)
    work["direction"] = work.apply(candle_direction, axis=1)
    work["hour_eat"] = work["time_eat"].dt.hour

    daily_rows = []
    for session_date, group in work.groupby("session_date"):
        group = group.sort_values("time_eat")
        total_high = group["high"].max()
        total_low = group["low"].min()
        first_open = group.iloc[0]["open"]
        last_close = group.iloc[-1]["close"]

        h2 = group[group["hour_eat"] == 14]
        h3 = group[group["hour_eat"] == 15]
        h4 = group[group["hour_eat"] == 16]

        pre3 = group[group["hour_eat"] <= 15]
        post3 = group[group["hour_eat"] >= 15]

        pre3_bias = _session_bias(pre3)
        post3_bias = _session_bias(post3)

        most_volatile = group.loc[group["range_pips"].idxmax()]

        daily_rows.append(
            {
                "session_date": session_date,
                "weekday": pd.Timestamp(session_date).day_name(),
                "candle_count": len(group),
                "total_range_pips": to_pips(total_high - total_low),
                "range_2_3_pips": _hour_range_pips(h2),
                "range_3_4_pips": _hour_range_pips(h3),
                "range_4_5_pips": _hour_range_pips(h4),
                "avg_candle_range_pips": round(group["range_pips"].mean(), 2),
                "direction": _session_bias(group),
                "breakout_after_3pm": _breakout_after_3pm(pre3, post3),
                "reversal_after_3pm": pre3_bias != post3_bias and pre3_bias != "sideways" and post3_bias != "sideways",
                "most_volatile_time": most_volatile["time_eat"].strftime("%H:%M"),
                "most_volatile_range_pips": most_volatile["range_pips"],
                "net_move_pips": to_pips(last_close - first_open),
            }
        )

    return pd.DataFrame(daily_rows)


def summarize_by_weekday(daily_df: pd.DataFrame) -> pd.DataFrame:
    if daily_df.empty:
        return pd.DataFrame()

    grouped = daily_df.groupby("weekday").agg(
        sessions=("session_date", "count"),
        avg_total_range_pips=("total_range_pips", "mean"),
        avg_range_2_3_pips=("range_2_3_pips", "mean"),
        avg_range_3_4_pips=("range_3_4_pips", "mean"),
        avg_range_4_5_pips=("range_4_5_pips", "mean"),
        avg_candle_range_pips=("avg_candle_range_pips", "mean"),
        avg_net_move_pips=("net_move_pips", "mean"),
        bullish_sessions=("direction", lambda s: (s == "bullish").sum()),
        bearish_sessions=("direction", lambda s: (s == "bearish").sum()),
        reversal_rate=("reversal_after_3pm", "mean"),
    )
    grouped["bias"] = grouped.apply(_weekday_bias, axis=1)
    return grouped.round(2)


def _hour_range_pips(hour_df: pd.DataFrame) -> float:
    if hour_df.empty:
        return 0.0
    return to_pips(hour_df["high"].max() - hour_df["low"].min())


def _session_bias(group: pd.DataFrame) -> str:
    if group.empty:
        return "sideways"
    move = group.iloc[-1]["close"] - group.iloc[0]["open"]
    if move > 0:
        return "bullish"
    if move < 0:
        return "bearish"
    return "sideways"


def _breakout_after_3pm(pre3: pd.DataFrame, post3: pd.DataFrame) -> str:
    if pre3.empty or post3.empty:
        return "none"
    pre_high = pre3["high"].max()
    pre_low = pre3["low"].min()
    post_high = post3["high"].max()
    post_low = post3["low"].min()

    broke_up = post_high > pre_high
    broke_down = post_low < pre_low
    if broke_up and broke_down:
        return "both"
    if broke_up:
        return "up"
    if broke_down:
        return "down"
    return "none"


def _weekday_bias(row) -> str:
    if row["avg_net_move_pips"] > 2:
        return "bullish"
    if row["avg_net_move_pips"] < -2:
        return "bearish"
    return "sideways"

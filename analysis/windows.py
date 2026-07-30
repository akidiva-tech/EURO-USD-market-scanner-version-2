from __future__ import annotations

import pandas as pd

import config
from analysis.settings import StudySettings
from analysis.sessions import filter_dataframe_to_session, session_for_hour
from analysis.utils import candle_direction, candle_range_pips, to_pips


def pick_top_slots(
    ranked: pd.DataFrame,
    count: int | None = None,
    min_gap_minutes: int | None = None,
    min_total_score: float | None = None,
) -> list[str]:
    """Return best-ranked slots that meet the minimum score threshold."""
    if ranked.empty:
        return []

    target_count = count or config.TOP_PREDICTIONS
    gap = min_gap_minutes if min_gap_minutes is not None else config.MIN_SLOT_GAP_MINUTES
    floor = min_total_score if min_total_score is not None else 0.0
    selected: list[str] = []

    for slot in ranked.index:
        if float(ranked.loc[slot, "total_score"]) < floor:
            break
        if len(selected) >= target_count:
            break
        slot_minutes = _time_to_minutes(slot)
        if all(abs(slot_minutes - _time_to_minutes(existing)) >= gap for existing in selected):
            selected.append(slot)

    return selected


def sort_slots_chronologically(slots: list[str]) -> list[str]:
    return sorted(slots, key=_time_to_minutes)


def pick_stake_duration(holding_moves: dict[int, float], action: str) -> tuple[int, str]:
    """Pick a stake hold of 5, 10, or 15 minutes based on historical follow-through."""
    options = [m for m in (5, 10, 15) if m in holding_moves]
    if not options:
        return 10, "default 10-minute stake; limited follow-through history for this slot."

    if action == "BUY":
        best = max(options, key=lambda m: holding_moves[m])
        weak_10 = 10 in holding_moves and 5 in holding_moves and holding_moves[10] < holding_moves[5] * 0.6
        if weak_10 and best != 5:
            return 5, "5-minute stake recommended; 10-minute follow-through has been weak at this slot."
        return best, f"{best}-minute stake aligns best with historical upward follow-through at this slot."

    if action == "SELL":
        best = min(options, key=lambda m: holding_moves[m])
        weak_10 = 10 in holding_moves and 5 in holding_moves and holding_moves[10] > holding_moves[5] * 0.6
        if weak_10 and best != 5:
            return 5, "5-minute stake recommended; 10-minute follow-through has been weak at this slot."
        return best, f"{best}-minute stake aligns best with historical downward follow-through at this slot."

    best = max(options, key=lambda m: abs(holding_moves[m]))
    return best, f"{best}-minute stake; direction is mixed so keep the hold short."


def resolve_trade_action(
    row: pd.Series,
    weekday_bias: str,
    live_bias: str = "sideways",
    micro_bias: str = "sideways",
) -> str:
    """Pick BUY/SELL using slot history plus recent macro direction."""
    slot_bias = slot_action(row, weekday_bias)
    macro_votes = [weekday_bias, live_bias, micro_bias]
    bull = macro_votes.count("bullish")
    bear = macro_votes.count("bearish")

    if bull >= 2 and bear == 0:
        return "BUY"
    if bear >= 2 and bull == 0:
        return "SELL"
    if slot_bias in {"BUY", "SELL"}:
        return slot_bias
    if bull > bear:
        return "BUY"
    if bear > bull:
        return "SELL"
    return "OBSERVE"


def slot_action(row: pd.Series, weekday_bias: str) -> str:
    if row["bullish_rate"] >= row["bearish_rate"] + 0.08:
        return "BUY"
    if row["bearish_rate"] >= row["bullish_rate"] + 0.08:
        return "SELL"
    if weekday_bias == "bullish":
        return "BUY"
    if weekday_bias == "bearish":
        return "SELL"
    return "OBSERVE"


def pick_top_slots_per_hour(
    history_df: pd.DataFrame,
    weekday: str,
    settings: StudySettings,
    session_profiles: dict | None = None,
    live_df: pd.DataFrame | None = None,
    as_of_eat=None,
) -> dict[int, list]:
    """Rank slots per hour; return trade and watchlist picks."""
    from analysis.slot_qualify import SlotPick, collect_slots_for_hour

    picks: dict[int, list[SlotPick]] = {}
    for hour in settings.hours_in_window():
        session = session_for_hour(hour)
        if session is None:
            picks[hour] = []
            continue
        session_df = filter_dataframe_to_session(history_df, session)
        hour_df = session_df[session_df["time_eat"].dt.hour == hour]
        ranked = rank_time_windows(hour_df, weekday)
        if ranked.empty:
            picks[hour] = []
            continue
        profile = (session_profiles or {}).get(session.id)
        if profile and live_df is not None and as_of_eat is not None:
            from analysis.metrics import analyze_daily_sessions
            from analysis.history import weighted_weekday_stats

            session_daily = analyze_daily_sessions(session_df)
            weighted = weighted_weekday_stats(session_daily, weekday)
            hour_picks = collect_slots_for_hour(
                ranked=ranked,
                session=session,
                session_history=session_df,
                session_profile=profile,
                weekday=weekday,
                weighted_stats=weighted,
                live_df=live_df,
                as_of_eat=as_of_eat,
                top_count=settings.top_predictions,
                min_gap_minutes=settings.min_slot_gap_minutes,
            )
            picks[hour] = [
                pick for pick in hour_picks if settings.slot_in_window(pick.slot)
            ]
        else:
            picks[hour] = []
    return picks


def rank_time_windows(df: pd.DataFrame, weekday: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    work["weekday"] = work["time_eat"].dt.day_name()
    work = work[work["weekday"] == weekday]
    if work.empty:
        return pd.DataFrame()

    work["slot_time"] = work["time_eat"].dt.strftime("%H:%M")
    work["range_pips"] = work.apply(candle_range_pips, axis=1)
    work["direction"] = work.apply(candle_direction, axis=1)

    slot_stats = work.groupby("slot_time").agg(
        candles=("range_pips", "count"),
        avg_range_pips=("range_pips", "mean"),
        max_range_pips=("range_pips", "max"),
        bullish_rate=("direction", lambda s: (s == "bullish").mean()),
        bearish_rate=("direction", lambda s: (s == "bearish").mean()),
    )

    slot_stats["trend_consistency"] = slot_stats[["bullish_rate", "bearish_rate"]].max(axis=1)
    slot_stats["reversal_risk"] = 1 - slot_stats["trend_consistency"]
    slot_stats["volatility_score"] = _normalize(slot_stats["avg_range_pips"])
    slot_stats["consistency_score"] = _normalize(slot_stats["trend_consistency"])
    slot_stats["reversal_score"] = 1 - _normalize(slot_stats["reversal_risk"])

    slot_stats["total_score"] = (
        slot_stats["volatility_score"] * 0.45
        + slot_stats["consistency_score"] * 0.35
        + slot_stats["reversal_score"] * 0.20
    )
    slot_stats = slot_stats.sort_values("total_score", ascending=False)
    slot_stats["weekday"] = weekday
    return slot_stats.round(3)


def average_holding_moves(df: pd.DataFrame, weekday: str, top_slot: str) -> dict[int, float]:
    result: dict[int, float] = {}
    for minutes in (5, 10, 15):
        moves = holding_moves_list(df, weekday, top_slot, minutes)
        if moves:
            result[minutes] = round(sum(moves) / len(moves), 1)
    return result


def holding_moves_list(
    df: pd.DataFrame,
    weekday: str,
    top_slot: str,
    stake_minutes: int,
) -> list[float]:
    if df.empty or not top_slot:
        return []

    work = df.copy()
    work["weekday"] = work["time_eat"].dt.day_name()
    work = work[work["weekday"] == weekday]
    if work.empty:
        return []

    moves: list[float] = []
    for _, group in work.groupby("session_date"):
        group = group.sort_values("time_eat")
        slot = group[group["time_eat"].dt.strftime("%H:%M") == top_slot]
        if slot.empty:
            continue

        pos = group.index.get_loc(slot.index[0])
        end_pos = min(pos + stake_minutes // 5, len(group) - 1)
        segment = group.iloc[pos : end_pos + 1]
        if segment.empty:
            continue
        moves.append(to_pips(segment.iloc[-1]["close"] - segment.iloc[0]["open"]))
    return moves


def best_holding_windows(df: pd.DataFrame, weekday: str, top_slot: str) -> dict[str, str]:
    moves = average_holding_moves(df, weekday, top_slot)
    if not moves:
        return {}

    windows: dict[str, str] = {}
    for minutes, label in ((5, "5-minute"), (10, "10-minute"), (15, "15-minute")):
        if minutes not in moves:
            continue
        end_minutes = _time_to_minutes(top_slot) + minutes
        end_time = _minutes_to_time(end_minutes)
        windows[label] = (
            f"{top_slot} - {end_time} EAT (avg net {moves[minutes]:+.1f} pips across sessions)"
        )
    return windows


def _time_to_minutes(slot: str) -> int:
    hour, minute = map(int, slot.split(":"))
    return hour * 60 + minute


def _minutes_to_time(total_minutes: int) -> str:
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def _normalize(series: pd.Series) -> pd.Series:
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series(0.5, index=series.index)
    return (series - min_val) / (max_val - min_val)

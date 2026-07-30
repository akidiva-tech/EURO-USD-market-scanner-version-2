from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

import config
from analysis.utils import to_pips


@dataclass
class TrendContext:
    bias: str
    net_move_pips: float
    sessions: int
    reversal_rate: float
    avg_range_pips: float
    label: str
    summary: str


@dataclass
class PredictionRefinement:
    outlook: str
    action: str
    decision: str
    reason: str
    recent_7: TrendContext | None
    recent_weekday_7: TrendContext | None
    live_trend: TrendContext | None
    micro_trend: TrendContext | None = None
    confidence_pct: int = 0


def summarize_recent_days(
    daily_df: pd.DataFrame,
    days: int = 7,
    weekday: str | None = None,
    label: str | None = None,
) -> TrendContext | None:
    if daily_df.empty:
        return None

    cutoff = datetime.now(ZoneInfo(config.SESSION_TZ)).date() - timedelta(days=days)
    recent = daily_df[daily_df["session_date"] >= cutoff]
    if weekday:
        recent = recent[recent["weekday"] == weekday]
    if recent.empty:
        return None

    net_move = float(recent["net_move_pips"].mean())
    reversal_rate = float(recent["reversal_after_3pm"].mean())
    avg_range = float(recent["total_range_pips"].mean())
    bias = _bias_from_move(net_move)
    display_label = label or (f"last {days} days" if not weekday else f"last {days} days ({weekday}s)")

    return TrendContext(
        bias=bias,
        net_move_pips=round(net_move, 1),
        sessions=len(recent),
        reversal_rate=round(reversal_rate, 2),
        avg_range_pips=round(avg_range, 1),
        label=display_label,
        summary=(
            f"{bias} bias across {len(recent)} session(s), "
            f"avg net {net_move:+.1f} pips, reversal rate {reversal_rate * 100:.0f}%."
        ),
    )


def analyze_live_trend(
    df: pd.DataFrame,
    now_eat: datetime | None = None,
    hours: int | None = None,
) -> TrendContext | None:
    if df.empty:
        return None

    now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
    window_hours = hours or config.LIVE_TREND_HOURS
    cutoff = now_eat - timedelta(hours=window_hours)
    recent = df[df["time_eat"] >= cutoff].sort_values("time_eat")

    if recent.empty:
        return TrendContext(
            bias="sideways",
            net_move_pips=0.0,
            sessions=0,
            reversal_rate=0.0,
            avg_range_pips=0.0,
            label="live_trend",
            summary=(
                f"No candle data in the last {window_hours} hours prior to this run. "
                "Run fetch to pull recent candles."
            ),
        )

    first_open = float(recent.iloc[0]["open"])
    last_close = float(recent.iloc[-1]["close"])
    net_move = to_pips(last_close - first_open)
    total_range = to_pips(recent["high"].max() - recent["low"].min())
    bias = _bias_from_move(net_move)
    start_label = recent.iloc[0]["time_eat"].strftime("%d/%m %H:%M")
    end_label = recent.iloc[-1]["time_eat"].strftime("%d/%m %H:%M")

    return TrendContext(
        bias=bias,
        net_move_pips=net_move,
        sessions=len(recent),
        reversal_rate=0.0,
        avg_range_pips=total_range,
        label="live_trend",
        summary=(
            f"{bias} over the last {window_hours} hours before this run "
            f"({start_label} to {end_label} EAT), net {net_move:+.1f} pips "
            f"across {len(recent)} candles."
        ),
    )


def analyze_micro_trend(
    df: pd.DataFrame,
    candle_count: int | None = None,
) -> TrendContext | None:
    if df.empty:
        return None

    count = candle_count or config.RECENT_CANDLE_COUNT
    recent = df.sort_values("time_eat").tail(count)
    if recent.empty:
        return None

    first_open = float(recent.iloc[0]["open"])
    last_close = float(recent.iloc[-1]["close"])
    net_move = to_pips(last_close - first_open)
    bias = _bias_from_move(net_move)
    start_time = recent.iloc[0]["time_eat"].strftime("%H:%M")
    end_time = recent.iloc[-1]["time_eat"].strftime("%H:%M")
    minutes = count * 5

    return TrendContext(
        bias=bias,
        net_move_pips=net_move,
        sessions=len(recent),
        reversal_rate=0.0,
        avg_range_pips=to_pips(recent["high"].max() - recent["low"].min()),
        label="micro_trend",
        summary=(
            f"{bias} over the last {minutes} minutes ({count} candles, "
            f"{start_time}-{end_time} EAT), net {net_move:+.1f} pips."
        ),
    )


def refine_prediction(
    base_action: str,
    base_decision: str,
    weekday: str,
    weekday_stats: pd.Series,
    daily_df: pd.DataFrame,
    candle_df: pd.DataFrame,
    now_eat: datetime | None = None,
    slot_score: float = 0.5,
) -> PredictionRefinement:
    now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
    recent_7 = summarize_recent_days(daily_df, days=config.RECENT_DAYS, label=f"last {config.RECENT_DAYS} days")
    recent_weekday_7 = summarize_recent_days(
        daily_df,
        days=config.RECENT_DAYS,
        weekday=weekday,
        label=f"last {config.RECENT_DAYS} days ({weekday}s)",
    )
    live_trend = analyze_live_trend(candle_df, now_eat=now_eat)
    micro_trend = analyze_micro_trend(candle_df)

    action_score = _action_score(base_action)
    weekday_score = _bias_score(str(weekday_stats["bias"]))
    weekday_recent_score = _bias_score(
        recent_weekday_7.bias if recent_weekday_7 else str(weekday_stats["bias"])
    )
    live_score = _bias_score(live_trend.bias if live_trend and live_trend.sessions else "sideways")
    micro_score = _bias_score(micro_trend.bias if micro_trend and micro_trend.sessions else "sideways")

    outlook, action, decision, outlook_note = _apply_outlook(
        base_action=base_action,
        base_decision=base_decision,
        slot_score=slot_score,
        action_score=action_score,
        weekday_recent_score=weekday_recent_score,
        live_score=live_score,
        micro_score=micro_score,
    )

    reason_parts = [
        f"{weekday_stats['bias']} {weekday} pattern over the last {config.ANALYSIS_DAYS} days"
    ]
    if recent_weekday_7:
        reason_parts.append(
            f"recent {weekday}s average {recent_weekday_7.net_move_pips:+.1f} pips"
        )
    if live_trend and live_trend.sessions and "No candle data" not in live_trend.summary:
        reason_parts.append(
            f"last {config.LIVE_TREND_HOURS} hours are {live_trend.bias} ({live_trend.net_move_pips:+.1f} pips)"
        )
    if micro_trend and micro_trend.sessions:
        reason_parts.append(
            f"last {config.RECENT_CANDLE_COUNT * 5} minutes are {micro_trend.bias} "
            f"({micro_trend.net_move_pips:+.1f} pips)"
        )
    reason_parts.append(outlook_note)

    from analysis.confidence import calculate_confidence

    live_supports = not _conflicts(action_score, live_score) if action_score else True
    confidence_pct = calculate_confidence(
        action,
        slot_score,
        outlook,
        float(weekday_stats["reversal_rate"]),
        micro_trend,
        int(weekday_stats.get("sessions", 0)),
        live_supports=live_supports,
    )

    return PredictionRefinement(
        outlook=outlook,
        action=action,
        decision=decision,
        reason=_join_reason(reason_parts),
        recent_7=recent_7,
        recent_weekday_7=recent_weekday_7,
        live_trend=live_trend,
        micro_trend=micro_trend,
        confidence_pct=confidence_pct,
    )


def _apply_outlook(
    base_action: str,
    base_decision: str,
    slot_score: float,
    action_score: int,
    weekday_recent_score: int,
    live_score: int,
    micro_score: int,
) -> tuple[str, str, str, str]:
    action = base_action
    decision = base_decision

    if base_action not in {"BUY", "SELL"} or slot_score < 0.45:
        return (
            "UNCHANGED",
            "OBSERVE",
            "No strong directional edge at this slot; wait for a clearer 5-minute candle.",
            "slot quality or direction is not strong enough for a stake recommendation.",
        )

    supporting = sum(
        1
        for score in (weekday_recent_score, live_score, micro_score)
        if score == action_score or score == 0
    )
    opposing = sum(
        1
        for score in (weekday_recent_score, live_score, micro_score)
        if _conflicts(action_score, score)
    )

    if opposing >= 2:
        outlook = "CONFLICTING"
        action = "OBSERVE"
        decision = (
            "Recent price action disagrees with this slot; wait for the next completed candle "
            "before staking."
        )
        note = "live and very recent candles conflict with the slot direction."
    elif opposing == 1:
        outlook = "WEAKENED"
        trade_word = "buy" if base_action == "BUY" else "sell"
        decision = (
            f"You may {trade_word} at the entry time, but only if the live 5-minute candle "
            f"confirms {trade_word} direction; keep the stake short."
        )
        note = "one recent check disagrees, so confirmation is required before staking."
    elif supporting >= 2 and slot_score >= 0.6:
        outlook = "IMPROVED"
        trade_word = "buy" if base_action == "BUY" else "sell"
        decision = (
            f"Favour a {base_action} stake at the entry time and hold for the suggested "
            f"duration; recent candles support the {trade_word} side."
        )
        note = "recent checks support the slot setup."
    else:
        outlook = "UNCHANGED"
        trade_word = "buy" if base_action == "BUY" else "sell"
        decision = (
            f"Favour a {base_action} stake at the entry time; confirm with the live candle "
            f"before committing, then hold for the suggested duration."
        )
        note = "setup is usable but not fully confirmed across all recent checks."

    return outlook, action, decision, note


def _conflicts(base_score: int, other_score: int) -> bool:
    if base_score == 0 or other_score == 0:
        return False
    return base_score != other_score


def _action_score(action: str) -> int:
    return {"BUY": 1, "SELL": -1, "OBSERVE": 0}.get(action, 0)


def _bias_score(bias: str) -> int:
    return {"bullish": 1, "bearish": -1, "sideways": 0}.get(bias, 0)


def _bias_from_move(net_move: float) -> str:
    if net_move > 2:
        return "bullish"
    if net_move < -2:
        return "bearish"
    return "sideways"


def _join_reason(parts: list[str]) -> str:
    if len(parts) == 1:
        return f"{parts[0]}."
    if len(parts) == 2:
        return f"{parts[0]}, and {parts[1]}."
    return f"{parts[0]}, {', '.join(parts[1:-1])}, and {parts[-1]}."

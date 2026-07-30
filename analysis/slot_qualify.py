from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from analysis.breakout import detect_breakout, last_completed_candle_bias
from analysis.dual_score import DualScoreResult, compute_dual_scores
from analysis.expected_value import compute_slot_expected_value
from analysis.reversal_utils import normalize_reversal_rate
from analysis.sample_tiers import (
    classify_sample_tier,
    effective_score_threshold,
    ev_required_for_tier,
    force_observe_for_tier,
)
from analysis.recent import analyze_live_trend, analyze_micro_trend
from analysis.session_analytics import SessionProfile
from analysis.session_strategy import LiveContext, apply_session_strategy, cap_stake_minutes
from analysis.sessions import MarketSession
from analysis.windows import average_holding_moves, pick_stake_duration, pick_top_slots, sort_slots_chronologically


@dataclass(frozen=True)
class SlotPick:
    slot: str
    tier: str  # "trade" | "watchlist"
    reason: str | None = None


def slot_qualification_status(
    slot: str,
    ranked: pd.DataFrame,
    session: MarketSession,
    session_history: pd.DataFrame,
    session_profile: SessionProfile,
    weekday: str,
    live_context: LiveContext,
    weekday_bias: str,
    reversal_rate: float,
) -> tuple[str, str | None]:
    """Return ('trade', None) or ('watchlist', reason)."""
    if slot not in ranked.index:
        return "watchlist", "Not enough history for this slot."

    slot_row = ranked.loc[slot]
    sample_count = int(slot_row["candles"])
    tier = classify_sample_tier(sample_count)
    if force_observe_for_tier(tier):
        return "watchlist", f"Insufficient samples (need {config.SAMPLE_TIER_TARGET}+ for trade)."

    if float(slot_row["total_score"]) < 0.35:
        return "watchlist", "Historical score too weak for this slot."

    dual = _score_slot(
        slot,
        ranked,
        session,
        session_profile,
        weekday_bias,
        reversal_rate,
        live_context,
    )
    threshold = effective_score_threshold(session.min_score, sample_count)
    winner = max(dual.buy_score, dual.sell_score)
    margin = config.SCORE_QUALIFY_SOFT_MARGIN if dual.action == "OBSERVE" else 0
    if winner < threshold - margin:
        return (
            "watchlist",
            f"Score {winner:.0f} below session {session.id} bar ({threshold:.0f}).",
        )

    if dual.action == "OBSERVE":
        return "watchlist", "Strategy read is observe-only — score shown, no trade."

    holding_moves = average_holding_moves(session_history, weekday, slot)
    stake_minutes, _ = pick_stake_duration(holding_moves, dual.action)
    stake_minutes = cap_stake_minutes(session.id, stake_minutes)

    if not ev_required_for_tier(tier):
        return "trade", None

    action = dual.action if dual.action in {"BUY", "SELL"} else (
        "BUY" if dual.buy_score >= dual.sell_score else "SELL"
    )
    ev = compute_slot_expected_value(
        session_history,
        weekday,
        slot,
        action,
        stake_minutes,
    )
    if ev.get("positive") is False:
        ev_val = ev.get("expected_value")
        ev_text = f"{ev_val:+.2f} pips" if ev_val is not None else "negative"
        return "watchlist", f"Expected value not positive ({ev_text}) — watchlist only."

    return "trade", None


def collect_slots_for_hour(
    ranked: pd.DataFrame,
    session: MarketSession,
    session_history: pd.DataFrame,
    session_profile: SessionProfile,
    weekday: str,
    weighted_stats: dict | None,
    live_df: pd.DataFrame,
    as_of_eat,
    top_count: int | None = None,
    min_gap_minutes: int | None = None,
) -> list[SlotPick]:
    """Return top-ranked slots as trade or watchlist picks."""
    if ranked.empty:
        return []

    candidates = pick_top_slots(
        ranked,
        count=top_count or config.TOP_PREDICTIONS,
        min_gap_minutes=min_gap_minutes,
    )
    if not candidates:
        return []

    weekday_bias = weighted_stats["bias"] if weighted_stats else "sideways"
    reversal_rate = normalize_reversal_rate(
        float(weighted_stats["reversal_rate"]) if weighted_stats else 0.0
    )
    live_context = _build_live_context(live_df, as_of_eat)

    picks: list[SlotPick] = []
    for slot in sort_slots_chronologically(candidates):
        tier, reason = slot_qualification_status(
            slot=slot,
            ranked=ranked,
            session=session,
            session_history=session_history,
            session_profile=session_profile,
            weekday=weekday,
            live_context=live_context,
            weekday_bias=weekday_bias,
            reversal_rate=reversal_rate,
        )
        picks.append(SlotPick(slot=slot, tier=tier, reason=reason))
    return picks


def _build_live_context(live_df: pd.DataFrame, as_of_eat) -> LiveContext:
    micro = analyze_micro_trend(live_df)
    live_1h = analyze_live_trend(live_df, now_eat=as_of_eat, hours=config.LIVE_TREND_1H)
    live_12h = analyze_live_trend(live_df, now_eat=as_of_eat)
    micro_bias = micro.bias if micro and micro.sessions else "sideways"
    live_1h_bias = live_1h.bias if live_1h and live_1h.sessions else "sideways"
    live_12h_bias = live_12h.bias if live_12h and live_12h.sessions else "sideways"
    return LiveContext(
        micro_bias=micro_bias,
        live_1h_bias=live_1h_bias,
        live_12h_bias=live_12h_bias,
        breakout=detect_breakout(live_df, as_of_eat=as_of_eat),
        completed_candle_bias=last_completed_candle_bias(live_df, as_of_eat=as_of_eat),
    )


def _score_slot(
    slot: str,
    ranked: pd.DataFrame,
    session: MarketSession,
    session_profile: SessionProfile,
    weekday_bias: str,
    reversal_rate: float,
    live_context: LiveContext,
) -> DualScoreResult:
    slot_row = ranked.loc[slot]
    sample_count = int(slot_row["candles"])
    dual = compute_dual_scores(
        slot_score=float(slot_row["total_score"]),
        bullish_rate=float(slot_row["bullish_rate"]),
        bearish_rate=float(slot_row["bearish_rate"]),
        sample_count=sample_count,
        weekday_bias=weekday_bias,
        live_12h_bias=live_context.live_12h_bias,
        live_1h_bias=live_context.live_1h_bias,
        micro_bias=live_context.micro_bias,
        session=session,
        reversal_rate=reversal_rate,
    )
    return apply_session_strategy(dual, session, session_profile, live_context)


def qualify_slots_for_hour(
    ranked: pd.DataFrame,
    session: MarketSession,
    session_history: pd.DataFrame,
    session_profile: SessionProfile,
    weekday: str,
    weighted_stats: dict | None,
    live_df: pd.DataFrame,
    as_of_eat,
    top_count: int | None = None,
    min_gap_minutes: int | None = None,
) -> list[str]:
    """Up to top_count slots passing dual score, sample depth, and EV gates."""
    picks = collect_slots_for_hour(
        ranked=ranked,
        session=session,
        session_history=session_history,
        session_profile=session_profile,
        weekday=weekday,
        weighted_stats=weighted_stats,
        live_df=live_df,
        as_of_eat=as_of_eat,
        top_count=top_count,
        min_gap_minutes=min_gap_minutes,
    )
    return [pick.slot for pick in picks if pick.tier == "trade"]


def slot_qualifies(
    slot: str,
    ranked: pd.DataFrame,
    session: MarketSession,
    session_history: pd.DataFrame,
    session_profile: SessionProfile,
    weekday: str,
    weighted_stats: dict | None = None,
    live_df: pd.DataFrame | None = None,
    as_of_eat=None,
    live_context: LiveContext | None = None,
    weekday_bias: str | None = None,
    reversal_rate: float | None = None,
) -> bool:
    if slot not in ranked.index:
        return False

    slot_row = ranked.loc[slot]
    sample_count = int(slot_row["candles"])
    if force_observe_for_tier(classify_sample_tier(sample_count)):
        return False

    if live_context is None:
        if live_df is None or as_of_eat is None:
            return False
        live_context = _build_live_context(live_df, as_of_eat)

    if weekday_bias is None:
        weekday_bias = weighted_stats["bias"] if weighted_stats else "sideways"
    if reversal_rate is None:
        reversal_rate = normalize_reversal_rate(
            float(weighted_stats["reversal_rate"]) if weighted_stats else 0.0
        )

    dual = _score_slot(
        slot,
        ranked,
        session,
        session_profile,
        weekday_bias,
        reversal_rate,
        live_context,
    )

    threshold = effective_score_threshold(session.min_score, sample_count)
    winner = max(dual.buy_score, dual.sell_score)
    margin = config.SCORE_QUALIFY_SOFT_MARGIN if dual.action == "OBSERVE" else 0
    if winner < threshold - margin:
        return False

    if dual.action == "OBSERVE":
        return True

    holding_moves = average_holding_moves(session_history, weekday, slot)
    stake_minutes, _ = pick_stake_duration(holding_moves, dual.action)
    stake_minutes = cap_stake_minutes(session.id, stake_minutes)

    tier = classify_sample_tier(sample_count)
    if not ev_required_for_tier(tier):
        return True

    action = dual.action if dual.action in {"BUY", "SELL"} else (
        "BUY" if dual.buy_score >= dual.sell_score else "SELL"
    )
    ev = compute_slot_expected_value(
        session_history,
        weekday,
        slot,
        action,
        stake_minutes,
    )
    return ev.get("positive") is not False

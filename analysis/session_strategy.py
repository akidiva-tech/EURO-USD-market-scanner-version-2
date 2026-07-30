from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from analysis.dual_score import DualScoreResult
from analysis.reversal_utils import normalize_reversal_rate
from analysis.sample_tiers import effective_score_threshold, apply_sample_tier_to_confidence
from analysis.session_analytics import SessionProfile
from analysis.sessions import MarketSession


@dataclass(frozen=True)
class SessionStrategy:
    max_stake_minutes: int
    reversal_penalty: float
    breakout_boost: float
    continuation_boost: float
    momentum_decay_penalty: float
    confidence_cap: int
    primary: bool = False


SESSION_STRATEGIES: dict[str, SessionStrategy] = {
    "A": SessionStrategy(
        max_stake_minutes=10,
        reversal_penalty=18,
        breakout_boost=0,
        continuation_boost=0,
        momentum_decay_penalty=8,
        confidence_cap=72,
    ),
    "B": SessionStrategy(
        max_stake_minutes=15,
        reversal_penalty=10,
        breakout_boost=14,
        continuation_boost=4,
        momentum_decay_penalty=6,
        confidence_cap=88,
    ),
    "C": SessionStrategy(
        max_stake_minutes=15,
        reversal_penalty=8,
        breakout_boost=6,
        continuation_boost=12,
        momentum_decay_penalty=6,
        confidence_cap=90,
    ),
    "D": SessionStrategy(
        max_stake_minutes=15,
        reversal_penalty=6,
        breakout_boost=8,
        continuation_boost=10,
        momentum_decay_penalty=5,
        confidence_cap=92,
        primary=True,
    ),
    "E": SessionStrategy(
        max_stake_minutes=15,
        reversal_penalty=10,
        breakout_boost=4,
        continuation_boost=8,
        momentum_decay_penalty=14,
        confidence_cap=85,
    ),
    "F": SessionStrategy(
        max_stake_minutes=10,
        reversal_penalty=16,
        breakout_boost=0,
        continuation_boost=0,
        momentum_decay_penalty=10,
        confidence_cap=70,
    ),
}


@dataclass
class LiveContext:
    micro_bias: str
    live_1h_bias: str
    live_12h_bias: str
    breakout: str | None = None
    completed_candle_bias: str = "sideways"


def apply_session_strategy(
    dual: DualScoreResult,
    session: MarketSession,
    profile: SessionProfile,
    live: LiveContext,
) -> DualScoreResult:
    strategy = SESSION_STRATEGIES.get(session.id)
    if strategy is None:
        return dual

    buy = dual.buy_score
    sell = dual.sell_score
    reason_parts = [dual.reason.rstrip(".")]

    reversal_hit = normalize_reversal_rate(profile.reversal_rate) >= 0.45
    if reversal_hit:
        rate = normalize_reversal_rate(profile.reversal_rate)
        penalty = strategy.reversal_penalty * rate
        buy -= penalty
        sell -= penalty
        reason_parts.append(f"session {session.id} reversal penalty ({rate:.0%})")

    if live.breakout == "up":
        buy += strategy.breakout_boost
        reason_parts.append("recent upside breakout")
    elif live.breakout == "down":
        sell += strategy.breakout_boost
        reason_parts.append("recent downside breakout")

    if _aligned(live.micro_bias, live.live_1h_bias, live.live_12h_bias):
        if live.micro_bias == "bullish":
            buy += strategy.continuation_boost
            reason_parts.append("trend continuation (live layers agree bullish)")
        elif live.micro_bias == "bearish":
            sell += strategy.continuation_boost
            reason_parts.append("trend continuation (live layers agree bearish)")

    if _momentum_decay(live.live_1h_bias, live.live_12h_bias):
        buy -= strategy.momentum_decay_penalty * 0.5
        sell -= strategy.momentum_decay_penalty * 0.5
        reason_parts.append("1h momentum fading vs 12h trend")

    if live.completed_candle_bias == "bullish":
        buy += 4
    elif live.completed_candle_bias == "bearish":
        sell += 4

    buy *= profile.confidence_multiplier
    sell *= profile.confidence_multiplier

    if strategy.primary:
        buy += 3
        sell += 3

    threshold = effective_score_threshold(session.min_score, dual.sample_count)
    if buy >= sell and buy >= threshold:
        action = "BUY"
        winner = buy
    elif sell > buy and sell >= threshold:
        action = "SELL"
        winner = sell
    else:
        action = "OBSERVE"
        winner = max(buy, sell)

    spread = abs(buy - sell)
    confidence = _dynamic_confidence(
        action=action,
        winner=winner,
        spread=spread,
        profile=profile,
        live=live,
        strategy=strategy,
        sample_tier=dual.sample_tier,
    )

    if action == "OBSERVE":
        reason = (
            f"Session {session.id} strategy: insufficient after adjustments "
            f"(buy={buy:.1f}, sell={sell:.1f}, need ≥{threshold:.0f})."
        )
    else:
        reason = f"Session {session.id} strategy: {action} (buy={buy:.1f}, sell={sell:.1f})."

    detail = "; ".join(reason_parts[1:]) if len(reason_parts) > 1 else ""
    if detail:
        reason = f"{reason} {detail}."

    return DualScoreResult(
        buy_score=round(buy, 2),
        sell_score=round(sell, 2),
        action=action,
        confidence=confidence,
        reason=reason,
        sample_tier=dual.sample_tier,
        sample_count=dual.sample_count,
        score_threshold=round(threshold, 1),
    )


def cap_stake_minutes(session_id: str, stake_minutes: int) -> int:
    strategy = SESSION_STRATEGIES.get(session_id)
    if strategy is None:
        return stake_minutes
    return min(stake_minutes, strategy.max_stake_minutes)


def _dynamic_confidence(
    action: str,
    winner: float,
    spread: float,
    profile: SessionProfile,
    live: LiveContext,
    strategy: SessionStrategy,
    sample_tier: str = "usable",
) -> int:
    confidence = winner * 0.45 + spread * 0.25
    confidence += profile.volatility_stability * 12
    confidence += min(profile.sample_days, 25) * 0.8

    if profile.historical_win_rate_pct is not None:
        confidence += (profile.historical_win_rate_pct - 50) * 0.25

    if action in {"BUY", "SELL"}:
        live_biases = [live.micro_bias, live.live_1h_bias, live.live_12h_bias]
        target = "bullish" if action == "BUY" else "bearish"
        agreement = sum(1 for b in live_biases if b == target)
        confidence += agreement * 5

    confidence = int(max(10, min(strategy.confidence_cap, round(confidence))))
    confidence = apply_sample_tier_to_confidence(confidence, sample_tier)
    if action == "OBSERVE":
        confidence = min(confidence, 45)
    return confidence


def _aligned(micro: str, hour: str, live: str) -> bool:
    if micro == "sideways":
        return False
    return micro == hour == live


def _momentum_decay(hour_bias: str, live_bias: str) -> bool:
    if hour_bias == "sideways" or live_bias == "sideways":
        return False
    return hour_bias != live_bias

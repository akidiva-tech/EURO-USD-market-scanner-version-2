from __future__ import annotations

from dataclasses import dataclass

import config
from analysis.reversal_utils import normalize_reversal_rate
from analysis.sample_tiers import (
    apply_sample_tier_to_confidence,
    classify_sample_tier,
    effective_score_threshold,
    force_observe_for_tier,
    sample_tier_label,
)
from analysis.sessions import MarketSession


@dataclass
class DualScoreResult:
    buy_score: float
    sell_score: float
    action: str
    confidence: int
    reason: str
    sample_tier: str = "insufficient"
    sample_count: int = 0
    score_threshold: float = 0.0


def _bias_points(bias: str, buy_weight: float, sell_weight: float) -> tuple[float, float]:
    if bias == "bullish":
        return buy_weight, 0.0
    if bias == "bearish":
        return 0.0, sell_weight
    return buy_weight * 0.15, sell_weight * 0.15


def compute_dual_scores(
    slot_score: float,
    bullish_rate: float,
    bearish_rate: float,
    sample_count: int,
    weekday_bias: str,
    live_12h_bias: str,
    live_1h_bias: str,
    micro_bias: str,
    session: MarketSession,
    reversal_rate: float = 0.0,
) -> DualScoreResult:
    tier = classify_sample_tier(sample_count)
    reversal_rate = normalize_reversal_rate(reversal_rate)

    if force_observe_for_tier(tier):
        return DualScoreResult(
            buy_score=0.0,
            sell_score=0.0,
            action="OBSERVE",
            confidence=apply_sample_tier_to_confidence(15, tier),
            reason=(
                f"{sample_tier_label(tier)}: {sample_count} samples in session {session.id} "
                f"(need {config.MIN_SLOT_SAMPLES}+ to score)."
            ),
            sample_tier=tier,
            sample_count=sample_count,
            score_threshold=float("inf"),
        )

    buy = slot_score * 35 + bullish_rate * 30
    sell = slot_score * 35 + bearish_rate * 30

    micro_buy, micro_sell = _bias_points(micro_bias, config.LIVE_WEIGHT_15M, config.LIVE_WEIGHT_15M)
    hour_buy, hour_sell = _bias_points(live_1h_bias, config.LIVE_WEIGHT_1H, config.LIVE_WEIGHT_1H)
    live_buy, live_sell = _bias_points(live_12h_bias, config.LIVE_WEIGHT_12H, config.LIVE_WEIGHT_12H)
    day_buy, day_sell = _bias_points(weekday_bias, config.LIVE_WEIGHT_WEEKDAY, config.LIVE_WEIGHT_WEEKDAY)

    buy += micro_buy + hour_buy + live_buy + day_buy
    sell += micro_sell + hour_sell + live_sell + day_sell

    buy -= reversal_rate * 12
    sell -= reversal_rate * 12

    if session.conservative:
        buy *= 0.92
        sell *= 0.92

    threshold = effective_score_threshold(session.min_score, sample_count)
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
    confidence = int(
        max(
            10,
            min(
                92,
                round(winner * 0.55 + spread * 0.25 + min(sample_count, 20) * 1.2),
            ),
        )
    )
    confidence = apply_sample_tier_to_confidence(confidence, tier)
    if action == "OBSERVE":
        confidence = min(confidence, 45)

    if action == "OBSERVE":
        reason = (
            f"Dual score insufficient in session {session.id} "
            f"(buy={buy:.1f}, sell={sell:.1f}, need ≥{threshold:.0f}, {sample_tier_label(tier)})."
        )
    else:
        reason = (
            f"Session {session.id}: {action} wins "
            f"(buy={buy:.1f}, sell={sell:.1f}, n={sample_count}, {sample_tier_label(tier)})."
        )

    return DualScoreResult(
        buy_score=round(buy, 2),
        sell_score=round(sell, 2),
        action=action,
        confidence=confidence,
        reason=reason,
        sample_tier=tier,
        sample_count=sample_count,
        score_threshold=round(threshold, 1),
    )

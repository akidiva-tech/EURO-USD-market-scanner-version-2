from __future__ import annotations

import config
from analysis.recent import TrendContext


def calculate_confidence(
    action: str,
    slot_score: float,
    outlook: str,
    reversal_rate: float,
    micro_trend: TrendContext | None,
    sessions_analyzed: int,
    live_supports: bool = True,
) -> int:
    confidence = slot_score * 40

    outlook_bonus = {
        "IMPROVED": 22,
        "UNCHANGED": 14,
        "WEAKENED": 8,
        "CONFLICTING": 4,
    }
    confidence += outlook_bonus.get(outlook, 10)
    confidence -= reversal_rate * 15

    if sessions_analyzed < 5:
        confidence -= 6
    elif sessions_analyzed >= 15:
        confidence += 4

    if not live_supports:
        confidence -= 10

    if action == "OBSERVE":
        confidence = min(confidence, 45)

    if micro_trend and micro_trend.sessions and action in {"BUY", "SELL"}:
        action_score = _action_score(action)
        micro_score = _bias_score(micro_trend.bias)
        if micro_score == action_score:
            confidence += 10
        elif micro_score == -action_score:
            confidence -= 12
        elif micro_trend.bias == "sideways":
            confidence -= 4

    return max(10, min(92, round(confidence)))


def _action_score(action: str) -> int:
    return {"BUY": 1, "SELL": -1, "OBSERVE": 0}.get(action, 0)


def _bias_score(bias: str) -> int:
    return {"bullish": 1, "bearish": -1, "sideways": 0}.get(bias, 0)

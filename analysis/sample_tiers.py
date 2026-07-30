from __future__ import annotations

import config


def classify_sample_tier(sample_count: int) -> str:
    if sample_count < config.MIN_SLOT_SAMPLES:
        return "insufficient"
    if sample_count <= config.SAMPLE_TIER_DEVELOPING_MAX:
        return "developing"
    if sample_count <= config.SAMPLE_TIER_LOW_MAX:
        return "low"
    if sample_count <= config.SAMPLE_TIER_USABLE_MAX:
        return "usable"
    return "strong"


def sample_tier_label(tier: str) -> str:
    return {
        "insufficient": f"insufficient samples (<{config.MIN_SLOT_SAMPLES})",
        "developing": (
            f"developing depth ({config.MIN_SLOT_SAMPLES}–{config.SAMPLE_TIER_DEVELOPING_MAX}, "
            f"target {config.SAMPLE_TIER_TARGET}+)"
        ),
        "low": (
            f"building depth ({config.SAMPLE_TIER_DEVELOPING_MAX + 1}–{config.SAMPLE_TIER_LOW_MAX}, "
            f"target {config.SAMPLE_TIER_TARGET}+)"
        ),
        "usable": f"usable depth ({config.SAMPLE_TIER_TARGET}–{config.SAMPLE_TIER_USABLE_MAX})",
        "strong": f"strong depth ({config.SAMPLE_TIER_STRONG_MIN}+)",
    }.get(tier, tier)


def sample_depth_progress(sample_count: int) -> dict:
    """Progress toward full-confidence sample target (12+)."""
    target = config.SAMPLE_TIER_TARGET
    tier = classify_sample_tier(sample_count)
    return {
        "count": sample_count,
        "target": target,
        "strong_target": config.SAMPLE_TIER_STRONG_MIN,
        "pct_toward_target": min(100, round(sample_count / target * 100)),
        "tier": tier,
        "tier_label": sample_tier_label(tier),
        "at_full_standard": sample_count >= target,
    }


def effective_score_threshold(session_min_score: float, sample_count: int) -> float:
    """
    Accepted score threshold ramps up as sample depth grows.
    Few samples → relaxed bar (setups can appear with low confidence).
    12+ samples → full session minimum. 20+ → slight ease when proven.
    """
    tier = classify_sample_tier(sample_count)
    base = float(session_min_score)
    if tier == "insufficient":
        return float("inf")
    if tier == "developing":
        return max(base - config.SAMPLE_TIER_DEVELOPING_SCORE_RELAX, base * 0.82)
    if tier == "low":
        return max(base - config.SAMPLE_TIER_LOW_SCORE_RELAX, base * 0.90)
    if tier == "usable":
        return base
    return max(base + config.SAMPLE_TIER_STRONG_SCORE_BONUS, base * 0.94)


def apply_sample_tier_to_confidence(confidence: int, tier: str) -> int:
    if tier == "insufficient":
        return min(confidence, 15)
    if tier == "developing":
        return min(confidence, config.SAMPLE_TIER_DEVELOPING_CONFIDENCE_CAP)
    if tier == "low":
        return min(confidence, config.SAMPLE_TIER_LOW_CONFIDENCE_CAP)
    if tier == "strong":
        return min(92, confidence + config.SAMPLE_TIER_STRONG_CONFIDENCE_BOOST)
    return confidence


def force_observe_for_tier(tier: str) -> bool:
    """Only block scoring when below absolute minimum samples."""
    return tier == "insufficient"


def ev_required_for_tier(tier: str) -> bool:
    """Skip EV gate for developing data until enough history exists."""
    return tier not in {"insufficient", "developing"}

from __future__ import annotations


def normalize_reversal_rate(value: float) -> float:
    """
    Reversal rate must be 0.0–1.0 (proportion).
    If a percentage (e.g. 45) was stored by mistake, convert it.
    """
    rate = float(value or 0)
    if rate > 1.0:
        rate = rate / 100.0
    return max(0.0, min(1.0, rate))

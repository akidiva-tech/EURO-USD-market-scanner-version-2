from __future__ import annotations

import pandas as pd

from analysis.confirmation import completed_candle_bias
from analysis.utils import candle_direction, candle_range_pips


def detect_breakout(
    df: pd.DataFrame,
    lookback: int = 12,
    min_range_pips: float = 2.0,
    as_of_eat=None,
) -> str | None:
    """Return 'up', 'down', or None for a recent range breakout on completed candles."""
    from analysis.confirmation import completed_candles

    work = completed_candles(df, as_of_eat=as_of_eat)
    if work.empty or len(work) < lookback + 2:
        return None

    work = work.sort_values("time_eat").tail(lookback + 2)
    prior = work.iloc[:-2]
    recent = work.iloc[-2:]

    if prior.empty or recent.empty:
        return None

    prior_high = float(prior["high"].max())
    prior_low = float(prior["low"].min())
    last = recent.iloc[-1]
    last_range = candle_range_pips(last)
    if last_range < min_range_pips:
        return None

    broke_up = float(last["close"]) > prior_high
    broke_down = float(last["close"]) < prior_low
    if broke_up and not broke_down:
        return "up"
    if broke_down and not broke_up:
        return "down"
    return None


def last_completed_candle_bias(
    df: pd.DataFrame,
    as_of_eat=None,
) -> str:
    return completed_candle_bias(df, as_of_eat=as_of_eat)


def breakout_summary(direction: str | None) -> str | None:
    if direction == "up":
        return "Price broke above the recent range (bullish breakout)."
    if direction == "down":
        return "Price broke below the recent range (bearish breakout)."
    return None

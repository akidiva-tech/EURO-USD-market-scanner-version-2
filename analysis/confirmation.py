from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

import config
from analysis.utils import (
    EAT,
    candle_body_pips,
    candle_direction,
    candle_range_pips,
    is_completed_candle,
)


@dataclass
class ConfirmationResult:
    mode: str
    passed: bool
    proposed_action: str
    final_action: str
    current_price: float
    checks: list[tuple[str, bool]]
    summary: str


@dataclass
class DualConfirmationResult:
    early: ConfirmationResult
    breakout: ConfirmationResult
    selected_mode: str
    passed: bool
    proposed_action: str
    final_action: str
    current_price: float
    checks: list[tuple[str, bool]]
    summary: str


def completed_candles(
    df: pd.DataFrame,
    as_of_eat: datetime | None = None,
) -> pd.DataFrame:
    return _completed_candles(df, as_of_eat=as_of_eat)


def completed_candle_bias(
    df: pd.DataFrame,
    as_of_eat: datetime | None = None,
) -> str:
    candles = _completed_candles(df, as_of_eat=as_of_eat)
    if candles.empty:
        return "sideways"
    return candle_direction(candles.iloc[-1])


def evaluate_confirmation(
    df: pd.DataFrame,
    proposed_action: str,
    current_price: float | None = None,
    as_of_eat: datetime | None = None,
    min_range_pips: float | None = None,
) -> DualConfirmationResult | None:
    if proposed_action not in {"BUY", "SELL"}:
        return None

    candles = _completed_candles(df, as_of_eat=as_of_eat)
    if len(candles) < 2:
        failed = ConfirmationResult(
            mode="early",
            passed=False,
            proposed_action=proposed_action,
            final_action="OBSERVE",
            current_price=current_price or 0.0,
            checks=[("Enough completed candles for confirmation", False)],
            summary="Not enough completed candles to run confirmation yet.",
        )
        return DualConfirmationResult(
            early=failed,
            breakout=failed,
            selected_mode="none",
            passed=False,
            proposed_action=proposed_action,
            final_action="OBSERVE",
            current_price=current_price or 0.0,
            checks=failed.checks,
            summary=failed.summary,
        )

    last = candles.iloc[-1]
    previous = candles.iloc[-2]
    price = current_price if current_price is not None else float(last["close"])
    avg_range = _average_range_pips(candles.tail(5))
    last_range = candle_range_pips(last)
    vol_floor = min_range_pips if min_range_pips is not None else avg_range * 0.35
    volatility_ok = last_range >= max(vol_floor, 1.0)
    no_reversal = (
        not _has_major_bearish_reversal(candles.tail(3), avg_range)
        if proposed_action == "BUY"
        else not _has_major_bullish_reversal(candles.tail(3), avg_range)
    )

    if proposed_action == "BUY":
        direction_ok = candle_direction(last) == "bullish"
        breakout_ok = price > float(previous["high"])
        early_checks = [
            ("Last completed candle is bullish", direction_ok),
            ("No major bearish reversal candle", no_reversal),
            ("Acceptable volatility (not a dead candle)", volatility_ok),
        ]
        breakout_checks = [
            ("Last completed candle is bullish", direction_ok),
            ("Price above previous candle high", breakout_ok),
            ("No major bearish reversal candle", no_reversal),
            ("Acceptable volatility (not a dead candle)", volatility_ok),
        ]
    else:
        direction_ok = candle_direction(last) == "bearish"
        breakout_ok = price < float(previous["low"])
        early_checks = [
            ("Last completed candle is bearish", direction_ok),
            ("No major bullish reversal candle", no_reversal),
            ("Acceptable volatility (not a dead candle)", volatility_ok),
        ]
        breakout_checks = [
            ("Last completed candle is bearish", direction_ok),
            ("Price below previous candle low", breakout_ok),
            ("No major bullish reversal candle", no_reversal),
            ("Acceptable volatility (not a dead candle)", volatility_ok),
        ]

    early = _build_mode_result("early", proposed_action, price, early_checks)
    breakout = _build_mode_result("breakout", proposed_action, price, breakout_checks)

    if early.passed:
        selected = early
        selected_mode = "early"
    elif breakout.passed:
        selected = breakout
        selected_mode = "breakout"
    else:
        selected = early
        selected_mode = "none"

    summary = selected.summary
    if selected_mode == "early":
        summary = f"Early confirmation passed for {proposed_action}."
    elif selected_mode == "breakout":
        summary = f"Breakout confirmation passed for {proposed_action}."
    else:
        summary = (
            f"Neither early nor breakout confirmation passed for {proposed_action}. "
            f"Early: {_failed_labels(early)}. Breakout: {_failed_labels(breakout)}."
        )

    return DualConfirmationResult(
        early=early,
        breakout=breakout,
        selected_mode=selected_mode,
        passed=selected.passed,
        proposed_action=proposed_action,
        final_action=selected.final_action,
        current_price=price,
        checks=selected.checks,
        summary=summary,
    )


def format_confirmation_lines(result: DualConfirmationResult | ConfirmationResult | None) -> list[str]:
    if result is None:
        return []

    if isinstance(result, DualConfirmationResult):
        lines = ["Confirmation:"]
        lines.append(f"Selected mode: {result.selected_mode}")
        for label, ok in result.checks:
            mark = "[OK]" if ok else "[--]"
            lines.append(f"{mark} {label}")
        lines.append(
            f"Early: {'PASS' if result.early.passed else 'FAIL'} | "
            f"Breakout: {'PASS' if result.breakout.passed else 'FAIL'}"
        )
        if result.passed:
            lines.append(f"Status: CONFIRMED for {result.proposed_action} ({result.selected_mode}).")
        else:
            lines.append(
                f"Status: NOT CONFIRMED - wait for setup ({result.proposed_action} blocked)."
            )
        return lines

    lines = ["Confirmation:"]
    for label, ok in result.checks:
        mark = "[OK]" if ok else "[--]"
        lines.append(f"{mark} {label}")
    if result.passed:
        lines.append(f"Status: CONFIRMED for {result.proposed_action}.")
    else:
        lines.append(
            f"Status: NOT CONFIRMED - wait for setup ({result.proposed_action} blocked)."
        )
    return lines


def _build_mode_result(
    mode: str,
    proposed_action: str,
    price: float,
    checks: list[tuple[str, bool]],
) -> ConfirmationResult:
    passed = all(ok for _, ok in checks)
    if passed:
        summary = f"{mode.title()} confirmation passed for {proposed_action}."
        final_action = proposed_action
    else:
        failed = [label for label, ok in checks if not ok]
        summary = f"{mode.title()} confirmation failed: {', '.join(failed)}."
        final_action = "OBSERVE"
    return ConfirmationResult(
        mode=mode,
        passed=passed,
        proposed_action=proposed_action,
        final_action=final_action,
        current_price=price,
        checks=checks,
        summary=summary,
    )


def _failed_labels(result: ConfirmationResult) -> str:
    failed = [label for label, ok in result.checks if not ok]
    return ", ".join(failed) if failed else "none"


def _completed_candles(df: pd.DataFrame, as_of_eat: datetime | None = None) -> pd.DataFrame:
    if df.empty:
        return df

    work = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(work["time_eat"]):
        work["time_eat"] = pd.to_datetime(work["time_eat"])

    work = work.sort_values("time_eat")
    mask = work["time_eat"].apply(
        lambda ts: is_completed_candle(
            ts.to_pydatetime().astimezone(EAT),
            as_of_eat=as_of_eat,
        )
    )
    return work[mask].copy()


def _average_range_pips(candles: pd.DataFrame) -> float:
    if candles.empty:
        return 3.0
    ranges = candles.apply(candle_range_pips, axis=1)
    return max(float(ranges.mean()), 1.0)


def _has_major_bearish_reversal(candles: pd.DataFrame, avg_range: float) -> bool:
    if len(candles) < 2:
        return False

    threshold = avg_range * config.REVERSAL_RANGE_MULTIPLIER
    for i in range(len(candles)):
        row = candles.iloc[i]
        if candle_direction(row) != "bearish":
            continue
        if candle_range_pips(row) >= threshold and _body_ratio(row) >= 0.5:
            return True
        if i > 0:
            prev = candles.iloc[i - 1]
            if row["close"] < prev["open"] and row["open"] > prev["close"]:
                return True
    return False


def _has_major_bullish_reversal(candles: pd.DataFrame, avg_range: float) -> bool:
    if len(candles) < 2:
        return False

    threshold = avg_range * config.REVERSAL_RANGE_MULTIPLIER
    for i in range(len(candles)):
        row = candles.iloc[i]
        if candle_direction(row) != "bullish":
            continue
        if candle_range_pips(row) >= threshold and _body_ratio(row) >= 0.5:
            return True
        if i > 0:
            prev = candles.iloc[i - 1]
            if row["close"] > prev["open"] and row["open"] < prev["close"]:
                return True
    return False


def _body_ratio(row) -> float:
    candle_range = candle_range_pips(row)
    if candle_range <= 0:
        return 0.0
    return candle_body_pips(row) / candle_range

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from analysis.sessions import MarketSession
from analysis.utils import candle_direction, candle_range_pips, to_pips
from analysis.windows import average_holding_moves


@dataclass
class SessionProfile:
    session_id: str
    ui_label: str
    sample_candles: int
    sample_days: int
    avg_range_pips: float
    avg_candle_range_pips: float
    avg_net_move_pips: float
    reversal_rate: float
    volatility_stability: float
    bullish_rate: float
    best_stake_minutes: int
    stake_win_rates: dict[int, float]
    confidence_multiplier: float = 1.0
    historical_win_rate_pct: float | None = None

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "ui_label": self.ui_label,
            "sample_candles": self.sample_candles,
            "sample_days": self.sample_days,
            "avg_range_pips": self.avg_range_pips,
            "avg_candle_range_pips": self.avg_candle_range_pips,
            "avg_net_move_pips": self.avg_net_move_pips,
            "reversal_rate": round(self.reversal_rate, 3),
            "volatility_stability": round(self.volatility_stability, 3),
            "bullish_rate": round(self.bullish_rate, 3),
            "best_stake_minutes": self.best_stake_minutes,
            "stake_win_rates": self.stake_win_rates,
            "confidence_multiplier": round(self.confidence_multiplier, 3),
            "historical_win_rate_pct": self.historical_win_rate_pct,
        }


def build_session_profile(
    session: MarketSession,
    session_df: pd.DataFrame,
    weekday: str | None = None,
    confidence_multiplier: float = 1.0,
    historical_win_rate_pct: float | None = None,
) -> SessionProfile:
    work = session_df.copy()
    if work.empty:
        return _empty_profile(session, confidence_multiplier, historical_win_rate_pct)

    if not pd.api.types.is_datetime64_any_dtype(work["time_eat"]):
        work["time_eat"] = pd.to_datetime(work["time_eat"])

    work["range_pips"] = work.apply(candle_range_pips, axis=1)
    work["direction"] = work.apply(candle_direction, axis=1)
    work["weekday"] = work["time_eat"].dt.day_name()

    weekday_work = work[work["weekday"] == weekday] if weekday else work
    if weekday_work.empty:
        weekday_work = work

    sample_days = int(weekday_work["session_date"].nunique())
    ranges = weekday_work["range_pips"]
    avg_candle = float(ranges.mean()) if len(ranges) else 0.0
    stability = _volatility_stability(ranges)

    daily_moves: list[float] = []
    reversal_flags: list[bool] = []
    for _, day_group in weekday_work.groupby("session_date"):
        day_group = day_group.sort_values("time_eat")
        if len(day_group) < 2:
            continue
        daily_moves.append(to_pips(day_group.iloc[-1]["close"] - day_group.iloc[0]["open"]))
        mid = len(day_group) // 2
        first_half = _half_bias(day_group.iloc[:mid])
        second_half = _half_bias(day_group.iloc[mid:])
        reversal_flags.append(
            first_half != second_half
            and first_half != "sideways"
            and second_half != "sideways"
        )

    avg_net = float(sum(daily_moves) / len(daily_moves)) if daily_moves else 0.0
    reversal_rate = float(sum(reversal_flags) / len(reversal_flags)) if reversal_flags else 0.0
    session_high = float(weekday_work.groupby("session_date")["high"].max().mean())
    session_low = float(weekday_work.groupby("session_date")["low"].min().mean())
    avg_range = to_pips(session_high - session_low) if sample_days else avg_candle * 12

    stake_win_rates = _stake_win_rates(weekday_work, weekday or weekday_work.iloc[0]["weekday"])
    best_stake = max(stake_win_rates, key=stake_win_rates.get) if stake_win_rates else 10

    return SessionProfile(
        session_id=session.id,
        ui_label=session.ui_label(),
        sample_candles=len(weekday_work),
        sample_days=sample_days,
        avg_range_pips=round(avg_range, 2),
        avg_candle_range_pips=round(avg_candle, 2),
        avg_net_move_pips=round(avg_net, 2),
        reversal_rate=reversal_rate,
        volatility_stability=stability,
        bullish_rate=float((weekday_work["direction"] == "bullish").mean()),
        best_stake_minutes=best_stake,
        stake_win_rates=stake_win_rates,
        confidence_multiplier=confidence_multiplier,
        historical_win_rate_pct=historical_win_rate_pct,
    )


def build_all_session_profiles(
    df: pd.DataFrame,
    weekday: str,
    learning_multipliers: dict[str, float] | None = None,
    historical_win_rates: dict[str, float] | None = None,
) -> dict[str, SessionProfile]:
    from analysis.sessions import MARKET_SESSIONS, filter_dataframe_to_session

    learning_multipliers = learning_multipliers or {}
    historical_win_rates = historical_win_rates or {}
    profiles: dict[str, SessionProfile] = {}
    for session in MARKET_SESSIONS:
        session_df = filter_dataframe_to_session(df, session)
        profiles[session.id] = build_session_profile(
            session,
            session_df,
            weekday=weekday,
            confidence_multiplier=learning_multipliers.get(session.id, 1.0),
            historical_win_rate_pct=historical_win_rates.get(session.id),
        )
    return profiles


def _empty_profile(
    session: MarketSession,
    confidence_multiplier: float,
    historical_win_rate_pct: float | None,
) -> SessionProfile:
    return SessionProfile(
        session_id=session.id,
        ui_label=session.ui_label(),
        sample_candles=0,
        sample_days=0,
        avg_range_pips=0.0,
        avg_candle_range_pips=0.0,
        avg_net_move_pips=0.0,
        reversal_rate=0.0,
        volatility_stability=0.5,
        bullish_rate=0.5,
        best_stake_minutes=10,
        stake_win_rates={5: 0.5, 10: 0.5, 15: 0.5},
        confidence_multiplier=confidence_multiplier,
        historical_win_rate_pct=historical_win_rate_pct,
    )


def _volatility_stability(ranges: pd.Series) -> float:
    if len(ranges) < 3:
        return 0.5
    mean = float(ranges.mean())
    if mean <= 0:
        return 0.5
    cv = float(ranges.std()) / mean
    return max(0.0, min(1.0, 1.0 - cv))


def _half_bias(group: pd.DataFrame) -> str:
    if group.empty:
        return "sideways"
    move = float(group.iloc[-1]["close"] - group.iloc[0]["open"])
    if move > 0:
        return "bullish"
    if move < 0:
        return "bearish"
    return "sideways"


def _stake_win_rates(session_df: pd.DataFrame, weekday: str) -> dict[int, float]:
    """Win rate per stake duration using the session's strongest-ranked slot as proxy."""
    if session_df.empty:
        return {5: 0.5, 10: 0.5, 15: 0.5}

    from analysis.windows import rank_time_windows

    hour = int(session_df.iloc[len(session_df) // 2]["time_eat"].hour)
    hour_df = session_df[session_df["time_eat"].dt.hour == hour]
    ranked = rank_time_windows(hour_df, weekday)
    if ranked.empty:
        return {5: 0.5, 10: 0.5, 15: 0.5}

    top_slot = ranked.index[0]
    holding_moves = average_holding_moves(session_df, weekday, top_slot)
    rates: dict[int, float] = {}
    for minutes in (5, 10, 15):
        move = holding_moves.get(minutes)
        if move is None:
            rates[minutes] = 0.5
        elif move > 0:
            rates[minutes] = min(0.85, 0.5 + abs(move) / 20)
        elif move < 0:
            rates[minutes] = min(0.85, 0.5 + abs(move) / 20)
        else:
            rates[minutes] = 0.5
    return rates

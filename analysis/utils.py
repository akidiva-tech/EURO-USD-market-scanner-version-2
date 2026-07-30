from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import config
from analysis.settings import StudySettings

EAT = ZoneInfo(config.SESSION_TZ)


def to_pips(value: float) -> float:
    return round(value / 0.0001, 1)


def candle_range_pips(row) -> float:
    return to_pips(row["high"] - row["low"])


def candle_body_pips(row) -> float:
    return to_pips(abs(row["close"] - row["open"]))


def candle_direction(row) -> str:
    if row["close"] > row["open"]:
        return "bullish"
    if row["close"] < row["open"]:
        return "bearish"
    return "sideways"


def _study_bounds(settings: StudySettings | None = None) -> tuple[int, int]:
    s = settings or StudySettings.from_config()
    return s.study_start_minutes(), s.study_end_minutes()


def session_window_utc(day: datetime) -> tuple[datetime, datetime]:
    if day.tzinfo is None:
        day = day.replace(tzinfo=EAT)
    else:
        day = day.astimezone(EAT)

    start_eat = day.replace(
        hour=config.STUDY_START_HOUR,
        minute=config.STUDY_START_MINUTE,
        second=0,
        microsecond=0,
    )
    if config.STUDY_END_HOUR >= 24:
        end_eat = (day + timedelta(days=1)).replace(
            hour=0,
            minute=config.STUDY_END_MINUTE,
            second=0,
            microsecond=0,
        )
    else:
        end_eat = day.replace(
            hour=config.STUDY_END_HOUR,
            minute=config.STUDY_END_MINUTE,
            second=0,
            microsecond=0,
        )
    return start_eat.astimezone(timezone.utc), end_eat.astimezone(timezone.utc)


def in_study_window_eat(dt_eat: datetime, settings: StudySettings | None = None) -> bool:
    start, end = _study_bounds(settings)
    current = dt_eat.hour * 60 + dt_eat.minute
    return start <= current < end


def in_session_window_eat(dt_eat: datetime) -> bool:
    return in_study_window_eat(dt_eat)


def in_session_window(dt_utc: datetime) -> bool:
    return in_study_window_eat(dt_utc.astimezone(EAT))


def filter_session_candles(df, settings: StudySettings | None = None):
    if df.empty:
        return df

    import pandas as pd

    work = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(work["time_eat"]):
        work["time_eat"] = pd.to_datetime(work["time_eat"])

    mask = work["time_eat"].apply(
        lambda ts: in_study_window_eat(ts.to_pydatetime().astimezone(EAT), settings)
    )
    return work[mask].copy()


def fetch_date_range(
    buffer_days: int = 5,
    incremental: bool = True,
) -> tuple[datetime, datetime]:
    from analysis.history import load_history_days
    from db.database import candle_coverage_start_eat, latest_candle_time_eat

    now_eat = datetime.now(EAT)
    lookback = load_history_days() + buffer_days
    full_start_day = (now_eat - timedelta(days=lookback)).date()
    full_start_eat = datetime.combine(full_start_day, datetime.min.time(), tzinfo=EAT)

    start_eat = full_start_eat
    if incremental:
        latest = latest_candle_time_eat()
        if latest is not None:
            inc_start = latest - timedelta(days=config.TWELVE_DATA_INCREMENTAL_OVERLAP_DAYS)
            start_eat = max(inc_start, full_start_eat)
            coverage_start = candle_coverage_start_eat()
            if coverage_start is not None and coverage_start > full_start_eat:
                start_eat = full_start_eat

    return start_eat.astimezone(timezone.utc), now_eat.astimezone(timezone.utc)


def format_api_datetime(dt: datetime) -> str:
    return dt.astimezone(EAT).strftime("%Y-%m-%d %H:%M:%S")


def is_completed_candle(dt_eat: datetime, as_of_eat: datetime | None = None) -> bool:
    reference = as_of_eat.astimezone(EAT) if as_of_eat else datetime.now(EAT)
    bucket_start = reference.replace(
        minute=(reference.minute // 5) * 5,
        second=0,
        microsecond=0,
    )
    return dt_eat < bucket_start

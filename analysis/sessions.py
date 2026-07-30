from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

import config


@dataclass(frozen=True)
class MarketSession:
    id: str
    name: str
    start_hour: int
    start_minute: int
    end_hour: int
    end_minute: int
    min_score: float
    conservative: bool = False

    @property
    def start_minutes(self) -> int:
        return self.start_hour * 60 + self.start_minute

    @property
    def end_minutes(self) -> int:
        if self.end_hour >= 24:
            return 24 * 60 + self.end_minute
        return self.end_hour * 60 + self.end_minute

    def label(self) -> str:
        end = "24:00" if self.end_hour >= 24 else f"{self.end_hour:02d}:{self.end_minute:02d}"
        return (
            f"Session {self.id} ({self.start_hour:02d}:{self.start_minute:02d}-"
            f"{end} EAT) — {self.name}"
        )

    def time_range(self) -> str:
        end = "24:00" if self.end_hour >= 24 else f"{self.end_hour:02d}:{self.end_minute:02d}"
        start = f"{self.start_hour:02d}:{self.start_minute:02d}"
        return f"{start} – {end} EAT"

    def ui_label(self) -> str:
        """Display label for the dashboard, e.g. 14:00 – 17:00 EAT London–NY overlap."""
        return f"{self.time_range()} {self.name}"


MARKET_SESSIONS: tuple[MarketSession, ...] = (
    MarketSession("A", "Asian / low liquidity", 0, 0, 7, 0, min_score=65, conservative=True),
    MarketSession("B", "London open", 7, 0, 10, 0, min_score=58),
    MarketSession("C", "London active", 10, 0, 14, 0, min_score=55),
    MarketSession("D", "London–NY overlap", 14, 0, 17, 0, min_score=50),
    MarketSession("E", "NY continuation", 17, 0, 20, 0, min_score=58),
    MarketSession("F", "Late NY", 20, 0, 24, 0, min_score=68, conservative=True),
)


def minutes_from_midnight(dt: datetime) -> int:
    return dt.hour * 60 + dt.minute


def session_at_minutes(total_minutes: int) -> MarketSession | None:
    for session in MARKET_SESSIONS:
        if session.start_minutes <= total_minutes < session.end_minutes:
            return session
    return None


def session_at_time(dt: datetime) -> MarketSession | None:
    return session_at_minutes(minutes_from_midnight(dt))


def session_for_hour(hour: int) -> MarketSession | None:
    return session_at_minutes(hour * 60)


def filter_dataframe_to_session(df: pd.DataFrame, session: MarketSession) -> pd.DataFrame:
    if df.empty:
        return df

    work = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(work["time_eat"]):
        work["time_eat"] = pd.to_datetime(work["time_eat"])

    mins = work["time_eat"].dt.hour * 60 + work["time_eat"].dt.minute
    mask = (mins >= session.start_minutes) & (mins < session.end_minutes)
    return work[mask].copy()


def sessions_in_study_window(start_hour: int, start_minute: int, end_hour: int, end_minute: int) -> list[MarketSession]:
    start = start_hour * 60 + start_minute
    end = end_hour * 60 + end_minute if end_hour < 24 else 24 * 60 + end_minute
    seen: set[str] = set()
    result: list[MarketSession] = []
    minute = start
    while minute < end:
        session = session_at_minutes(minute)
        if session and session.id not in seen:
            seen.add(session.id)
            result.append(session)
        minute += 5
    return result


def session_to_dict(session: MarketSession) -> dict:
    return {
        "id": session.id,
        "name": session.name,
        "label": session.label(),
        "ui_label": session.ui_label(),
        "time_range": session.time_range(),
    }


def current_session_payload(now_eat: datetime | None = None) -> dict:
    from analysis.utils import EAT

    now_eat = now_eat or datetime.now(EAT)
    session = session_at_time(now_eat)
    time_label = now_eat.strftime("%H:%M EAT")
    if session is None:
        return {
            "time_eat": time_label,
            "id": None,
            "name": None,
            "ui_label": None,
            "time_range": None,
            "summary": f"No active session at {time_label}.",
        }
    return {
        "time_eat": time_label,
        **session_to_dict(session),
        "summary": f"Current session: {session.ui_label()} (now {time_label})",
    }

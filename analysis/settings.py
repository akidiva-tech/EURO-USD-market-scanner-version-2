from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

import config


@dataclass
class StudySettings:
    start_hour: int = 0
    start_minute: int = 0
    end_hour: int = 24
    end_minute: int = 0
    top_predictions: int = 2
    min_slot_gap_minutes: int = 5
    report_date: str = ""

    @classmethod
    def from_config(cls) -> StudySettings:
        return cls(
            start_hour=config.STUDY_START_HOUR,
            start_minute=config.STUDY_START_MINUTE,
            end_hour=config.STUDY_END_HOUR,
            end_minute=config.STUDY_END_MINUTE,
            top_predictions=config.TOP_PREDICTIONS,
            min_slot_gap_minutes=config.MIN_SLOT_GAP_MINUTES,
        )

    @staticmethod
    def _trading_bounds_minutes() -> tuple[int, int]:
        return (
            config.TRADING_START_HOUR * 60 + config.TRADING_START_MINUTE,
            config.TRADING_END_HOUR * 60 + config.TRADING_END_MINUTE,
        )

    @classmethod
    def login_study_window(cls, now_eat: datetime | None = None) -> tuple[int, int, int, int]:
        """Legacy: current hour → next hour in EAT (e.g. 15:38 → 15:00–16:00)."""
        now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
        _, trading_end = cls._trading_bounds_minutes()

        start = now_eat.hour * 60
        end = min(start + 60, trading_end)

        if end <= start:
            end = trading_end
            start = max(0, end - 60)

        return start // 60, start % 60, end // 60, end % 60

    @classmethod
    def rolling_study_window(cls, now_eat: datetime | None = None) -> tuple[int, int, int, int]:
        """Live window: 5 minutes ago through 55 minutes ahead (60-minute span)."""
        now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
        trading_start, trading_end = cls._trading_bounds_minutes()
        now_minutes = now_eat.hour * 60 + now_eat.minute

        start = max(trading_start, now_minutes - config.ROLLING_WINDOW_BACK_MINUTES)
        end = min(trading_end, now_minutes + config.ROLLING_WINDOW_AHEAD_MINUTES)

        if end <= start:
            end = min(trading_end, start + 60)

        return start // 60, start % 60, end // 60, end % 60

    @classmethod
    def eat_form_defaults(cls, now_eat: datetime | None = None) -> StudySettings:
        """Defaults for the web form: today in EAT and the rolling live window."""
        now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
        start_hour, start_minute, end_hour, end_minute = cls.rolling_study_window(now_eat)
        return cls(
            start_hour=start_hour,
            start_minute=start_minute,
            end_hour=end_hour,
            end_minute=end_minute,
            top_predictions=config.TOP_PREDICTIONS,
            min_slot_gap_minutes=config.MIN_SLOT_GAP_MINUTES,
            report_date=now_eat.date().isoformat(),
        )

    @classmethod
    def from_form(cls, data: dict) -> StudySettings:
        now_eat = datetime.now(ZoneInfo(config.SESSION_TZ))
        defaults = cls.eat_form_defaults(now_eat)
        report_date = str(data.get("report_date", defaults.report_date)).strip()
        is_today = report_date == now_eat.date().isoformat()

        if is_today:
            start_hour, start_minute, end_hour, end_minute = cls.rolling_study_window(now_eat)
        else:
            start_hour = int(data.get("start_hour", defaults.start_hour))
            start_minute = int(data.get("start_minute", defaults.start_minute))
            end_hour = int(data.get("end_hour", defaults.end_hour))
            end_minute = int(data.get("end_minute", defaults.end_minute))

        return cls(
            start_hour=start_hour,
            start_minute=start_minute,
            end_hour=end_hour,
            end_minute=end_minute,
            top_predictions=int(data.get("top_predictions", defaults.top_predictions)),
            min_slot_gap_minutes=int(
                data.get("min_slot_gap_minutes", defaults.min_slot_gap_minutes)
            ),
            report_date=report_date,
        )

    def effective_report_date(self, now_eat: datetime | None = None) -> date:
        if self.report_date:
            return date.fromisoformat(self.report_date)
        now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
        return now_eat.date()

    def report_as_of_eat(self, now_eat: datetime | None = None) -> datetime:
        now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
        report_day = self.effective_report_date(now_eat)
        if report_day == now_eat.date():
            return now_eat
        end_hour = 23 if self.end_hour >= 24 else self.end_hour
        end_minute = 59 if self.end_hour >= 24 else self.end_minute
        return datetime(
            report_day.year,
            report_day.month,
            report_day.day,
            end_hour,
            end_minute,
            tzinfo=ZoneInfo(config.SESSION_TZ),
        )

    def window_label(self) -> str:
        end_h = self.end_hour
        end_m = self.end_minute
        end_text = "24:00" if end_h >= 24 else f"{end_h:02d}:{end_m:02d}"
        return (
            f"{self.start_hour:02d}:{self.start_minute:02d} - "
            f"{end_text} EAT"
        )

    @classmethod
    def trading_window_label(cls) -> str:
        end_h = config.TRADING_END_HOUR
        end_m = config.TRADING_END_MINUTE
        end_text = "24:00" if end_h >= 24 else f"{end_h:02d}:{end_m:02d}"
        return (
            f"{config.TRADING_START_HOUR:02d}:{config.TRADING_START_MINUTE:02d} - "
            f"{end_text} EAT"
        )

    def trading_hours_error(self) -> str | None:
        start = self.study_start_minutes()
        end = self.study_end_minutes()
        trading_start, trading_end = self._trading_bounds_minutes()

        if start >= end:
            return "Study end must be after study start."

        if start < trading_start or end > trading_end:
            return (
                f"Study window must be within {self.trading_window_label()}. "
                f"Your window is {self.window_label()}."
            )
        return None

    def to_dict(self) -> dict:
        return asdict(self)

    def study_start_minutes(self) -> int:
        return self.start_hour * 60 + self.start_minute

    def study_end_minutes(self) -> int:
        if self.end_hour >= 24:
            return 24 * 60 + self.end_minute
        return self.end_hour * 60 + self.end_minute

    def hours_in_window(self) -> list[int]:
        hours: list[int] = []
        minute = self.study_start_minutes()
        end = self.study_end_minutes()
        while minute < end:
            hours.append(minute // 60)
            minute += 5
        return sorted(set(hours))

    def slot_in_window(self, slot: str) -> bool:
        hour, minute = map(int, slot.split(":"))
        slot_minutes = hour * 60 + minute
        return self.study_start_minutes() <= slot_minutes <= self.study_end_minutes()

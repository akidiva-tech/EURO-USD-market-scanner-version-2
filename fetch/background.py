"""Background incremental candle refresh for the web dashboard."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime

import config
from analysis.utils import EAT, fetch_date_range
from db.database import init_db, latest_candle_time_eat, log_fetch

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_started = False
_last_fetch_at: datetime | None = None
_last_fetch_status = "idle"
_last_fetch_message = "Not started"
_last_fetch_count = 0


def candle_refresh_status() -> dict:
    latest = latest_candle_time_eat()
    return {
        "interval_minutes": config.CANDLE_AUTO_REFRESH_MINUTES,
        "last_fetch_at": _last_fetch_at.isoformat() if _last_fetch_at else None,
        "last_fetch_status": _last_fetch_status,
        "last_fetch_message": _last_fetch_message,
        "last_fetch_count": _last_fetch_count,
        "latest_candle_eat": latest.isoformat() if latest else None,
    }


def run_incremental_fetch() -> int:
    """Fetch and store candles incrementally. Returns rows upserted."""
    global _last_fetch_at, _last_fetch_status, _last_fetch_message, _last_fetch_count

    if not config.TWELVE_DATA_API_KEY:
        _last_fetch_status = "skipped"
        _last_fetch_message = "Missing TWELVE_DATA_API_KEY"
        return 0

    with _lock:
        try:
            from fetch.twelvedata_client import TwelveDataFetcher

            init_db()
            start_utc, end_utc = fetch_date_range()
            count = TwelveDataFetcher().fetch_and_store(start_utc, end_utc)
            _last_fetch_at = datetime.now(EAT)
            _last_fetch_status = "ok"
            _last_fetch_count = count
            _last_fetch_message = f"Stored {count} candle rows."
            log_fetch("ok", count, _last_fetch_message)
            return count
        except Exception as exc:
            _last_fetch_at = datetime.now(EAT)
            _last_fetch_status = "error"
            _last_fetch_message = str(exc)
            logger.exception("Background candle refresh failed")
            log_fetch("error", 0, _last_fetch_message)
            return 0


def _refresh_loop() -> None:
    # First refresh soon after startup so stale data is updated without blocking the UI.
    time.sleep(5)
    run_incremental_fetch()

    while True:
        time.sleep(config.CANDLE_AUTO_REFRESH_MINUTES * 60)
        run_incremental_fetch()


def start_background_candle_refresh() -> None:
    global _started
    if _started:
        return
    _started = True
    thread = threading.Thread(target=_refresh_loop, name="candle-refresh", daemon=True)
    thread.start()

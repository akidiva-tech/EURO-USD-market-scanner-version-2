from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import requests

import config
from analysis.utils import EAT, format_api_datetime, is_completed_candle
from db.database import log_fetch, upsert_candles

ProgressCallback = Callable[[dict], None]


class TwelveDataFetcher:
    def __init__(self) -> None:
        if not config.TWELVE_DATA_API_KEY:
            raise ValueError(
                "Missing TWELVE_DATA_API_KEY. Copy .env.example to .env and add your Twelve Data API key."
            )
        self.session = requests.Session()

    def fetch_and_store(
        self,
        start_utc: datetime,
        end_utc: datetime,
        on_progress: ProgressCallback | None = None,
    ) -> int:
        count = 0
        for event in self.iter_fetch_and_store(start_utc, end_utc):
            if on_progress:
                on_progress(event)
            if event.get("done"):
                count = int(event["count"])
        return count

    def iter_fetch_and_store(
        self,
        start_utc: datetime,
        end_utc: datetime,
    ):
        start_eat = start_utc.astimezone(EAT)
        end_eat = end_utc.astimezone(EAT)
        cursor = start_eat
        first_request = True
        total_chunks = self._count_chunks(start_eat, end_eat)
        chunk_index = 0
        total_stored = 0
        total_rows = 0

        while cursor < end_eat:
            chunk_index += 1
            chunk_end = min(cursor + timedelta(days=config.TWELVE_DATA_CHUNK_DAYS), end_eat)
            yield {
                "chunk": chunk_index,
                "total_chunks": total_chunks,
                "message": (
                    f"Fetching chunk {chunk_index}/{total_chunks}: "
                    f"{format_api_datetime(cursor)} to {format_api_datetime(chunk_end)}"
                ),
            }
            payload = self._request(
                start_date=format_api_datetime(cursor),
                end_date=format_api_datetime(chunk_end),
                order="asc",
            )
            rows = self._parse_values(payload.get("values", []))
            total_rows += len(rows)
            if rows:
                stored = upsert_candles(rows)
                total_stored += stored
                yield {
                    "chunk": chunk_index,
                    "total_chunks": total_chunks,
                    "rows": len(rows),
                    "stored": stored,
                    "message": (
                        f"Chunk {chunk_index}/{total_chunks}: "
                        f"{len(rows)} candles ({stored} upserted)."
                    ),
                }
            cursor = chunk_end

            if not first_request and chunk_index < total_chunks:
                time.sleep(config.TWELVE_DATA_MIN_REQUEST_INTERVAL)
            first_request = False

        if total_rows == 0:
            log_fetch("warning", 0, "No candles returned from Twelve Data.")
            yield {"message": "No candles returned from Twelve Data.", "done": True, "count": 0}
            return

        log_fetch("ok", total_stored, f"Stored {total_stored} candle rows from Twelve Data.")
        yield {
            "message": f"Stored {total_stored} candle rows ({total_rows} fetched).",
            "stored": total_stored,
            "done": True,
            "count": total_stored,
        }

    @staticmethod
    def _count_chunks(start_eat: datetime, end_eat: datetime) -> int:
        total = 0
        cursor = start_eat
        while cursor < end_eat:
            total += 1
            cursor = min(cursor + timedelta(days=config.TWELVE_DATA_CHUNK_DAYS), end_eat)
        return max(total, 1)

    def latest_completed_candle(self) -> dict | None:
        payload = self._request(outputsize=48, order="desc")
        for value in payload.get("values", []):
            row = self._parse_value(value)
            if row:
                return row
        return None

    def _request(self, **params: object) -> dict:
        query = {
            "symbol": config.SYMBOL,
            "interval": config.INTERVAL,
            "timezone": config.SESSION_TZ,
            "outputsize": config.TWELVE_DATA_OUTPUT_SIZE,
            "apikey": config.TWELVE_DATA_API_KEY,
            **params,
        }
        response = self.session.get(config.TWELVE_DATA_BASE_URL, params=query, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") == "error":
            raise ValueError(payload.get("message", "Twelve Data API error"))
        return payload

    def _parse_values(self, values: list[dict]) -> list[dict]:
        rows: list[dict] = []
        for value in values:
            row = self._parse_value(value)
            if row:
                rows.append(row)
        return rows

    def _parse_value(self, value: dict) -> dict | None:
        dt_eat = datetime.strptime(value["datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=EAT)
        dt_utc = dt_eat.astimezone(timezone.utc)
        if not is_completed_candle(dt_eat):
            return None

        volume = value.get("volume")
        return {
            "time_utc": dt_utc.isoformat(),
            "time_eat": dt_eat.isoformat(),
            "session_date": dt_eat.date().isoformat(),
            "open": float(value["open"]),
            "high": float(value["high"]),
            "low": float(value["low"]),
            "close": float(value["close"]),
            "volume": int(float(volume)) if volume not in (None, "", "None") else None,
            "complete": True,
        }

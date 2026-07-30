from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import config
from analysis.live_recording_report import build_live_recording_report
from analysis.marked_report import build_marked_report, build_marks_modal_report
from analysis.predictions import build_predictions_payload
from analysis.session_dashboard import backfill_snapshot_outcomes, build_session_dashboard
from analysis.settings import StudySettings
from db.database import (
    delete_prediction_feedback,
    init_db,
    list_session_dates,
    load_session_candles,
    save_prediction_feedback,
    save_prediction_run,
)
from fetch.background import candle_refresh_status, run_incremental_fetch, start_background_candle_refresh

app = Flask(__name__, template_folder="templates")
app.config["TEMPLATES_AUTO_RELOAD"] = True
start_background_candle_refresh()


def _latest_price(on_progress=None, use_live_api: bool = True) -> float | None:
    if not use_live_api:
        return None
    if on_progress:
        on_progress({"message": "Fetching latest live price..."})
    if not config.TWELVE_DATA_API_KEY:
        return None
    try:
        from fetch.twelvedata_client import TwelveDataFetcher

        candle = TwelveDataFetcher().latest_completed_candle()
        if candle:
            if on_progress:
                on_progress({"message": f"Live price: {float(candle['close']):.5f}"})
            return float(candle["close"])
    except Exception as exc:
        if on_progress:
            on_progress({"message": f"Live price unavailable: {exc}"})
    return None


def _run_predictions(settings: StudySettings, do_fetch: bool = False) -> dict:
    for event in run_predictions_with_progress(settings, do_fetch):
        if event.get("step") == "done":
            return event["result"]
    return {"error": "Prediction run did not complete."}


def run_predictions_with_progress(
    settings: StudySettings,
    do_fetch: bool = False,
) -> Iterator[dict]:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now_eat = datetime.now(ZoneInfo(config.SESSION_TZ))
    is_today = settings.effective_report_date(now_eat) == now_eat.date()

    if hours_error := settings.trading_hours_error():
        yield {"step": "error", "message": hours_error, "pct": 100}
        yield {
            "step": "done",
            "message": "Complete.",
            "pct": 100,
            "result": {
                "error": hours_error,
                "study_window": settings.window_label(),
                "settings": settings.to_dict(),
            },
        }
        return

    yield {"step": "init", "message": "Initializing database...", "pct": 5}
    init_db()

    if do_fetch:
        from analysis.utils import fetch_date_range
        from fetch.twelvedata_client import TwelveDataFetcher

        start_utc, end_utc = fetch_date_range()
        yield {
            "step": "fetch",
            "message": "Starting Twelve Data download (this can take a minute)...",
            "pct": 10,
        }

        fetcher = TwelveDataFetcher()
        count = 0
        for info in fetcher.iter_fetch_and_store(start_utc, end_utc):
            if info.get("done"):
                count = int(info.get("count", 0))
                continue
            chunk = info.get("chunk", 0)
            total = info.get("total_chunks", 1) or 1
            pct = 10 + int((chunk / total) * 55)
            yield {
                "step": "fetch",
                "message": info.get("message", "Fetching candles..."),
                "pct": min(pct, 65),
                **info,
            }
        yield {
            "step": "store",
            "message": f"Stored {count} candle rows.",
            "pct": 70,
            "stored": count,
        }
    else:
        yield {"step": "load", "message": "Loading candles from database...", "pct": 25}

    yield {"step": "analyze", "message": "Analyzing sessions and ranking slots...", "pct": 82}
    df = load_session_candles()
    yield {
        "step": "price",
        "message": "Resolving current price for confirmation checks...",
        "pct": 88,
    }

    price_events: list[dict] = []

    def price_progress(info: dict) -> None:
        price_events.append(
            {
                "step": "price",
                "message": info.get("message", "Updating price..."),
                "pct": 90,
            }
        )

    current_price = _latest_price(on_progress=price_progress, use_live_api=is_today)
    for event in price_events:
        yield event
    if current_price is None and not df.empty:
        current_price = float(df.iloc[-1]["close"])
        yield {
            "step": "price",
            "message": f"Using latest stored close: {current_price:.5f}",
            "pct": 92,
        }

    yield {"step": "predict", "message": "Building hourly predictions...", "pct": 95}
    payload = build_predictions_payload(df, settings, current_price=current_price)
    payload["fetched"] = do_fetch
    if not payload.get("error"):
        all_predictions = [
            prediction
            for hour in payload.get("hours", [])
            for prediction in hour.get("predictions", [])
        ]
        save_prediction_run(
            payload["report_date"],
            payload["study_window"],
            settings.to_dict(),
            all_predictions,
        )
        backfill_snapshot_outcomes(df)
        payload["live_recording"] = build_live_recording_report(
            payload["report_date"],
            payload["study_window"],
            df,
        )
    else:
        payload["live_recording"] = None
    yield {
        "step": "done",
        "message": "Complete.",
        "pct": 100,
        "result": payload,
    }


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.after_request
def _no_cache(response):
    if response.content_type and "text/html" in response.content_type:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


@app.get("/api/candles/status")
def api_candles_status():
    init_db()
    return jsonify(candle_refresh_status())


@app.post("/api/candles/refresh")
def api_candles_refresh():
    init_db()
    count = run_incremental_fetch()
    status = candle_refresh_status()
    status["stored"] = count
    return jsonify(status)


@app.get("/")
def index():
    defaults = StudySettings.eat_form_defaults()
    today = defaults.report_date
    return render_template(
        "index.html",
        defaults=defaults.to_dict(),
        today=today,
        available_dates=list_session_dates(),
    )


@app.post("/api/predictions/stream")
def api_predictions_stream():
    data = request.get_json(silent=True) or {}
    settings = StudySettings.from_form(data)
    do_fetch = bool(data.get("fetch", False))

    def generate():
        try:
            for event in run_predictions_with_progress(settings, do_fetch=do_fetch):
                yield _sse_event(event)
        except Exception as exc:
            yield _sse_event({"step": "error", "message": str(exc), "pct": 100})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/predictions")
def api_predictions():
    data = request.get_json(silent=True) or {}
    settings = StudySettings.from_form(data)
    do_fetch = bool(data.get("fetch", False))
    payload = _run_predictions(settings, do_fetch=do_fetch)
    return jsonify(payload)


@app.get("/api/predictions")
def api_predictions_get():
    settings = StudySettings.from_form(request.args)
    do_fetch = request.args.get("fetch", "0") == "1"
    payload = _run_predictions(settings, do_fetch=do_fetch)
    return jsonify(payload)


@app.post("/api/feedback")
def api_feedback_save():
    data = request.get_json(silent=True) or {}
    report_date = str(data.get("report_date", "")).strip()
    slot = str(data.get("slot", "")).strip()
    study_window = str(data.get("study_window", "")).strip()
    result = str(data.get("result", "")).strip().lower()
    if not report_date or not slot or not study_window:
        return jsonify({"error": "report_date, slot, and study_window are required."}), 400
    if result not in {"passed", "failed"}:
        return jsonify({"error": "result must be 'passed' or 'failed'."}), 400

    init_db()
    save_prediction_feedback(
        report_date=report_date,
        slot=slot,
        study_window=study_window,
        user_result=result,
        setup_action=str(data.get("setup_action", "")),
        final_action=str(data.get("final_action", "")),
        system_confirmed=bool(data.get("system_confirmed", False)),
        weekday_bias=str(data.get("weekday_bias", "")),
        live_bias=str(data.get("live_bias", "")),
        micro_bias=str(data.get("micro_bias", "")),
    )
    return jsonify({"ok": True, "slot": slot, "result": result})


@app.get("/api/sessions/dashboard")
def api_sessions_dashboard():
    init_db()
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import config

    df = load_session_candles()
    weekday = request.args.get("weekday")
    now_eat = datetime.now(ZoneInfo(config.SESSION_TZ))
    return jsonify(
        build_session_dashboard(
            df,
            weekday=weekday or now_eat.strftime("%A"),
            now_eat=now_eat,
        )
    )


@app.get("/api/report/live-recording")
def api_live_recording_report():
    init_db()
    settings = StudySettings.from_form(request.args.to_dict())
    if not settings.report_date:
        return jsonify({"error": "report_date is required."}), 400

    df = load_session_candles()
    return jsonify(
        build_live_recording_report(
            settings.effective_report_date().isoformat(),
            settings.window_label(),
            df,
        )
    )


@app.get("/api/report/marks")
def api_marks_modal_report():
    init_db()
    confirmed = request.args.get("confirmed", "all")
    bias = request.args.get("bias", "all")
    if confirmed not in {"all", "confirmed", "not_confirmed"}:
        return jsonify({"error": "confirmed must be all, confirmed, or not_confirmed."}), 400
    if bias not in {"all", "bullish", "bearish", "sideways"}:
        return jsonify({"error": "bias must be all, bullish, bearish, or sideways."}), 400
    return jsonify(build_marks_modal_report(confirmed=confirmed, bias=bias))


@app.get("/api/feedback/report")
def api_feedback_report():
    init_db()
    report_date = request.args.get("report_date") or None
    study_window = request.args.get("study_window") or None
    confirmed = request.args.get("confirmed", "all")
    if confirmed not in {"all", "confirmed", "not_confirmed"}:
        return jsonify({"error": "confirmed must be all, confirmed, or not_confirmed."}), 400
    return jsonify(
        build_marked_report(
            report_date=report_date,
            study_window=study_window,
            confirmed=confirmed,
        )
    )


@app.delete("/api/feedback")
def api_feedback_delete():
    data = request.get_json(silent=True) or {}
    report_date = str(data.get("report_date", "")).strip()
    slot = str(data.get("slot", "")).strip()
    study_window = str(data.get("study_window", "")).strip()
    if not report_date or not slot or not study_window:
        return jsonify({"error": "report_date, slot, and study_window are required."}), 400

    init_db()
    delete_prediction_feedback(report_date, slot, study_window)
    return jsonify({"ok": True, "slot": slot})


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=False)

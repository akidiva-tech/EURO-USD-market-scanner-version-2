from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

import config
from analysis.breakout import detect_breakout, last_completed_candle_bias
from analysis.confirmation import evaluate_confirmation
from analysis.dual_score import compute_dual_scores
from analysis.expected_value import compute_slot_expected_value
from analysis.history import weighted_weekday_stats
from analysis.metrics import analyze_daily_sessions, summarize_by_weekday
from analysis.recent import analyze_live_trend, analyze_micro_trend, refine_prediction
from analysis.session_analytics import build_all_session_profiles
from analysis.session_dashboard import build_session_dashboard
from analysis.session_learning import session_learning_stats
from analysis.reversal_utils import normalize_reversal_rate
from analysis.sample_tiers import classify_sample_tier, sample_depth_progress, sample_tier_label
from analysis.session_strategy import LiveContext, apply_session_strategy, cap_stake_minutes
from analysis.settings import StudySettings
from analysis.sessions import (
    MARKET_SESSIONS,
    current_session_payload,
    filter_dataframe_to_session,
    session_for_hour,
    session_to_dict,
    sessions_in_study_window,
)
from analysis.utils import EAT, filter_session_candles
from analysis.windows import (
    average_holding_moves,
    pick_stake_duration,
    pick_top_slots_per_hour,
    rank_time_windows,
    sort_slots_chronologically,
)
from db.database import list_session_dates, load_prediction_feedback


def build_predictions_payload(
    df: pd.DataFrame,
    settings: StudySettings,
    current_price: float | None = None,
    now_eat: datetime | None = None,
) -> dict:
    now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
    report_day = settings.effective_report_date(now_eat)
    as_of_eat = settings.report_as_of_eat(now_eat)
    weekday_name = report_day.strftime("%A")
    is_today = report_day == now_eat.date()
    available_dates = list_session_dates()

    payload = {
        "engine_version": "v2",
        "generated_at": now_eat.strftime("%Y-%m-%d %H:%M:%S EAT"),
        "report_date": report_day.isoformat(),
        "report_label": f"{weekday_name} {report_day.day}/{report_day.month}/{report_day.year}",
        "is_today": is_today,
        "weekday": weekday_name,
        "study_window": settings.window_label(),
        "study_window_full": f"{settings.window_label()} (24h EAT)",
        "settings": settings.to_dict(),
        "available_dates": available_dates,
        "micro_trend": None,
        "hours": [],
        "day_report": None,
        "error": None,
        "session_candles": 0,
        "current_session": current_session_payload(now_eat),
        "market_sessions": [session_to_dict(s) for s in MARKET_SESSIONS],
        "active_sessions": [
            s.ui_label()
            for s in sessions_in_study_window(
                settings.start_hour,
                settings.start_minute,
                settings.end_hour,
                settings.end_minute,
            )
        ],
    }

    if hours_error := settings.trading_hours_error():
        payload["error"] = hours_error
        return payload

    if report_day > now_eat.date():
        payload["error"] = "Report date cannot be in the future."
        return payload

    if df.empty:
        payload["error"] = "No candle data in database. Run fetch first."
        return payload

    point_in_time_df = _filter_to_as_of(df, as_of_eat)
    if point_in_time_df.empty:
        payload["error"] = f"No candle data available for {payload['report_label']}."
        return payload

    micro = analyze_micro_trend(point_in_time_df)
    if micro:
        payload["micro_trend"] = {
            "bias": micro.bias,
            "net_move_pips": micro.net_move_pips,
            "summary": micro.summary,
        }

    study_df = filter_session_candles(df, settings)
    payload["session_candles"] = len(study_df)
    if study_df.empty:
        payload["error"] = (
            f"No candles in study window ({settings.window_label()}). "
            "Widen the window or run fetch."
        )
        return payload

    daily_df = analyze_daily_sessions(study_df)
    weekday_df = summarize_by_weekday(daily_df)
    if weekday_name not in weekday_df.index:
        payload["error"] = f"Not enough {weekday_name} sessions in the last 30 days."
        return payload

    today_stats = weekday_df.loc[weekday_name]
    live_trend = analyze_live_trend(point_in_time_df, now_eat=as_of_eat)
    live_1h = analyze_live_trend(
        point_in_time_df,
        now_eat=as_of_eat,
        hours=config.LIVE_TREND_1H,
    )
    payload["trend_context"] = _build_trend_context(
        weekday_name=weekday_name,
        today_stats=today_stats,
        live_trend=live_trend,
        live_1h=live_1h,
        micro=micro,
    )
    user_feedback = load_prediction_feedback(
        report_day.isoformat(),
        settings.window_label(),
    )
    learning_multipliers, historical_win_rates, _learning_counts = session_learning_stats()
    session_profiles = build_all_session_profiles(
        df,
        weekday_name,
        learning_multipliers,
        historical_win_rates,
    )
    payload["session_profiles"] = {
        sid: profile.to_dict() for sid, profile in session_profiles.items()
    }
    payload["session_dashboard"] = build_session_dashboard(
        df,
        weekday=weekday_name,
        now_eat=now_eat,
    )
    slots_by_hour = pick_top_slots_per_hour(
        df,
        weekday_name,
        settings,
        session_profiles=session_profiles,
        live_df=point_in_time_df,
        as_of_eat=as_of_eat,
    )
    all_predictions: list[dict] = []
    prediction_index = 0

    for hour in settings.hours_in_window():
        session = session_for_hour(hour)
        if session is None:
            continue
        session_history = filter_dataframe_to_session(df, session)
        session_daily = analyze_daily_sessions(session_history)
        weighted_stats = weighted_weekday_stats(session_daily, weekday_name)
        hour_slots = slots_by_hour.get(hour, [])
        hour_df = session_history[session_history["time_eat"].dt.hour == hour]
        ranked = rank_time_windows(hour_df, weekday_name)
        hour_block = {
            "hour": hour,
            "hour_label": f"{hour:02d}:00 EAT",
            "session_id": session.id,
            "session_label": session.ui_label(),
            "predictions": [],
            "status": "OK",
            "message": None,
        }
        if not hour_slots:
            hour_block["status"] = "NO SETUP"
            hour_block["message"] = (
                f"No ranked slots in the rolling window for {weekday_name} hour {hour:02d}."
            )
            payload["hours"].append(hour_block)
            continue
        for slot_pick in hour_slots:
            slot = slot_pick.slot
            if slot not in ranked.index:
                continue
            prediction_index += 1
            prediction = _build_slot_prediction_dict(
                index=prediction_index,
                slot=slot,
                ranked=ranked,
                session=session,
                session_history=session_history,
                session_profile=session_profiles[session.id],
                weighted_stats=weighted_stats,
                today_name=weekday_name,
                today_stats=today_stats,
                full_df=point_in_time_df,
                as_of_eat=as_of_eat,
                current_price=current_price,
                card_tier=slot_pick.tier,
                watchlist_reason=slot_pick.reason,
            )
            prediction["user_feedback"] = user_feedback.get(slot)
            hour_block["predictions"].append(prediction)
            all_predictions.append(prediction)
        payload["hours"].append(hour_block)

    if not all_predictions:
        payload["notice"] = (
            "No slots in this rolling window — widen the window or wait for upcoming "
            "5-minute entry times."
        )
        payload["day_report"] = _build_day_report([], payload["report_label"])
        payload["user_feedback_summary"] = _build_feedback_summary([])
        return payload

    all_predictions.sort(key=lambda p: _slot_minutes(p["slot"]))
    for idx, prediction in enumerate(all_predictions, start=1):
        prediction["index"] = idx
    for hour_block in payload["hours"]:
        hour_block["predictions"].sort(key=lambda p: _slot_minutes(p["slot"]))
        for idx, prediction in enumerate(hour_block["predictions"], start=1):
            prediction["index"] = next(
                p["index"] for p in all_predictions if p["slot"] == prediction["slot"]
            )

    payload["day_report"] = _build_day_report(all_predictions, payload["report_label"])
    payload["user_feedback_summary"] = _build_feedback_summary(all_predictions)
    return payload


def _slot_minutes(slot: str) -> int:
    hour, minute = map(int, slot.split(":"))
    return hour * 60 + minute


def _build_trend_context(weekday_name, today_stats, live_trend, live_1h, micro) -> dict:
    live_bias = live_trend.bias if live_trend and live_trend.sessions else "sideways"
    live_pips = live_trend.net_move_pips if live_trend and live_trend.sessions else 0.0
    live_1h_bias = live_1h.bias if live_1h and live_1h.sessions else "sideways"
    live_1h_pips = live_1h.net_move_pips if live_1h and live_1h.sessions else 0.0
    micro_bias = micro.bias if micro and micro.sessions else "sideways"
    micro_pips = micro.net_move_pips if micro and micro.sessions else 0.0
    weekday_bias = str(today_stats["bias"])
    return {
        "weekday_bias": weekday_bias,
        "weekday_label": f"{weekday_bias} {weekday_name}",
        "weekday_net_pips": round(float(today_stats["avg_net_move_pips"]), 1),
        "live_bias": live_bias,
        "live_pips": round(float(live_pips), 1),
        "live_summary": live_trend.summary if live_trend else None,
        "live_1h_bias": live_1h_bias,
        "live_1h_pips": round(float(live_1h_pips), 1),
        "live_1h_summary": live_1h.summary if live_1h else None,
        "micro_bias": micro_bias,
        "micro_pips": round(float(micro_pips), 1),
        "micro_summary": micro.summary if micro else None,
        "summary": (
            f"{weekday_bias} {weekday_name} pattern | "
            f"1h {live_1h_bias} ({live_1h_pips:+.1f} pips) | "
            f"12h {live_bias} ({live_pips:+.1f} pips) | "
            f"15m {micro_bias} ({micro_pips:+.1f} pips)"
        ),
    }


def _build_feedback_summary(predictions: list[dict]) -> dict:
    marked = [p for p in predictions if p.get("user_feedback")]
    passed = sum(1 for p in marked if p["user_feedback"]["result"] == "passed")
    failed = sum(1 for p in marked if p["user_feedback"]["result"] == "failed")
    return {
        "marked": len(marked),
        "passed": passed,
        "failed": failed,
        "total": len(predictions),
    }


def _filter_to_as_of(df: pd.DataFrame, as_of_eat: datetime) -> pd.DataFrame:
    work = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(work["time_eat"]):
        work["time_eat"] = pd.to_datetime(work["time_eat"])
    cutoff = pd.Timestamp(as_of_eat)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize(EAT)
    return work[work["time_eat"] <= cutoff].copy()


def _build_marker_report(confirmation, setup_action: str) -> dict:
    if setup_action not in {"BUY", "SELL"}:
        return {
            "status": "n/a",
            "passed_count": 0,
            "failed_count": 0,
            "total": 0,
            "summary": "No BUY/SELL setup for this slot — observation only.",
            "markers": [],
        }

    if not confirmation or not confirmation.checks:
        return {
            "status": "failed",
            "passed_count": 0,
            "failed_count": 0,
            "total": 0,
            "summary": "Confirmation checks could not run yet.",
            "markers": [],
        }

    markers = [
        {
            "label": label,
            "status": "passed" if passed else "failed",
        }
        for label, passed in confirmation.checks
    ]
    passed_count = sum(1 for marker in markers if marker["status"] == "passed")
    failed_count = len(markers) - passed_count

    if confirmation.passed:
        summary = (
            f"All {len(markers)} checks passed — {setup_action} is confirmed for entry."
        )
        status = "passed"
    else:
        failed_labels = [marker["label"] for marker in markers if marker["status"] == "failed"]
        summary = (
            f"{passed_count}/{len(markers)} checks passed. "
            f"Failed: {'; '.join(failed_labels)}."
        )
        status = "failed"

    return {
        "status": status,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total": len(markers),
        "summary": summary,
        "markers": markers,
    }


def _build_day_report(predictions: list[dict], report_label: str) -> dict:
    total = len(predictions)
    confirmed = sum(
        1 for p in predictions if p.get("marker_report", {}).get("status") == "passed"
    )
    blocked = sum(
        1 for p in predictions if p.get("marker_report", {}).get("status") == "failed"
    )
    observe = total - confirmed - blocked

    if confirmed == total:
        summary = f"All {total} slots confirmed for {report_label}."
    elif confirmed == 0 and blocked > 0:
        summary = (
            f"No slots confirmed for {report_label}. "
            f"{blocked} blocked by live confirmation checks."
        )
    else:
        summary = (
            f"{confirmed} of {total} slots confirmed for {report_label}. "
            f"{blocked} blocked, {observe} observe-only."
        )

    return {
        "total": total,
        "confirmed": confirmed,
        "blocked": blocked,
        "observe_only": observe,
        "summary": summary,
    }


def _build_slot_prediction_dict(
    index: int,
    slot: str,
    ranked: pd.DataFrame,
    session,
    session_history: pd.DataFrame,
    session_profile,
    weighted_stats: dict | None,
    today_name: str,
    today_stats: pd.Series,
    full_df: pd.DataFrame,
    as_of_eat: datetime,
    current_price: float | None,
    card_tier: str = "trade",
    watchlist_reason: str | None = None,
) -> dict:
    slot_row = ranked.loc[slot]
    slot_score = float(slot_row["total_score"])
    sample_count = int(slot_row["candles"])
    holding_moves = average_holding_moves(session_history, today_name, slot)
    micro_trend = analyze_micro_trend(full_df)
    live_trend = analyze_live_trend(full_df, now_eat=as_of_eat)
    live_1h = analyze_live_trend(full_df, now_eat=as_of_eat, hours=config.LIVE_TREND_1H)
    live_bias = live_trend.bias if live_trend and live_trend.sessions else "sideways"
    live_1h_bias = live_1h.bias if live_1h and live_1h.sessions else "sideways"
    micro_bias = micro_trend.bias if micro_trend and micro_trend.sessions else "sideways"
    weekday_bias = (
        weighted_stats["bias"]
        if weighted_stats
        else str(today_stats["bias"])
    )
    reversal_rate = normalize_reversal_rate(
        float(weighted_stats["reversal_rate"])
        if weighted_stats
        else float(today_stats.get("reversal_rate", 0))
    )
    sample_tier = classify_sample_tier(sample_count)

    dual = compute_dual_scores(
        slot_score=slot_score,
        bullish_rate=float(slot_row["bullish_rate"]),
        bearish_rate=float(slot_row["bearish_rate"]),
        sample_count=sample_count,
        weekday_bias=weekday_bias,
        live_12h_bias=live_bias,
        live_1h_bias=live_1h_bias,
        micro_bias=micro_bias,
        session=session,
        reversal_rate=reversal_rate,
    )
    live_context = LiveContext(
        micro_bias=micro_bias,
        live_1h_bias=live_1h_bias,
        live_12h_bias=live_bias,
        breakout=detect_breakout(full_df, as_of_eat=as_of_eat),
        completed_candle_bias=last_completed_candle_bias(full_df, as_of_eat=as_of_eat),
    )
    dual = apply_session_strategy(dual, session, session_profile, live_context)
    base_action = dual.action
    suggested_action = base_action
    if suggested_action not in {"BUY", "SELL"}:
        suggested_action = "BUY" if dual.buy_score >= dual.sell_score else "SELL"

    stake_minutes, stake_note = pick_stake_duration(holding_moves, base_action)
    stake_minutes = cap_stake_minutes(session.id, stake_minutes)
    session_daily = analyze_daily_sessions(session_history)
    refinement = refine_prediction(
        base_action,
        _decision_for_action(base_action),
        today_name,
        today_stats,
        session_daily,
        full_df,
        now_eat=as_of_eat,
        slot_score=slot_score,
    )
    if sample_count < config.MIN_SLOT_SAMPLES:
        refinement = refinement.__class__(
            outlook="UNCHANGED",
            action="OBSERVE",
            decision=refinement.decision,
            reason=dual.reason,
            recent_7=refinement.recent_7,
            recent_weekday_7=refinement.recent_weekday_7,
            live_trend=refinement.live_trend,
            micro_trend=refinement.micro_trend,
            confidence_pct=dual.confidence,
        )
    elif refinement.action in {"BUY", "SELL"}:
        stake_minutes, stake_note = pick_stake_duration(holding_moves, refinement.action)

    confidence = dual.confidence if base_action in {"BUY", "SELL"} else min(
        dual.confidence, refinement.confidence_pct
    )
    if refinement.action == "OBSERVE" and base_action in {"BUY", "SELL"}:
        confidence = min(confidence, refinement.confidence_pct)

    expected_value = compute_slot_expected_value(
        session_history,
        today_name,
        slot,
        refinement.action,
        stake_minutes,
    )
    if refinement.action in {"BUY", "SELL"} and expected_value.get("positive") is not True:
        if expected_value.get("expected_value") is not None:
            refinement = refinement.__class__(
                outlook="UNCHANGED",
                action="OBSERVE",
                decision="Expected value is not positive — skip this slot.",
                reason=expected_value.get("reason", "Non-positive expected value."),
                recent_7=refinement.recent_7,
                recent_weekday_7=refinement.recent_weekday_7,
                live_trend=refinement.live_trend,
                micro_trend=refinement.micro_trend,
                confidence_pct=min(dual.confidence, 40),
            )

    confirmation = evaluate_confirmation(
        full_df,
        refinement.action,
        current_price,
        as_of_eat=as_of_eat,
        min_range_pips=session_profile.avg_candle_range_pips * 0.45,
    )
    final_action = refinement.action
    if confirmation:
        final_action = confirmation.final_action

    reason = dual.reason
    if refinement.reason and sample_tier in {"usable", "strong"}:
        reason = f"{dual.reason.rstrip('.')}; {refinement.reason.rstrip('.')}."
    if expected_value.get("expected_value") is not None and refinement.action == "OBSERVE":
        if "Expected value" in (refinement.decision or ""):
            reason = f"{reason.rstrip('.')}; {expected_value['reason']}."
    if stake_note and final_action in {"BUY", "SELL"}:
        reason = f"{reason.rstrip('.')}; {stake_note}"
    if confirmation and not confirmation.passed and refinement.action in {"BUY", "SELL"}:
        reason = f"{reason.rstrip('.')}; {confirmation.summary}"

    marker_report = _build_marker_report(confirmation, refinement.action)
    checks = marker_report["markers"]
    if card_tier == "watchlist":
        refinement = refinement.__class__(
            outlook="UNCHANGED",
            action="OBSERVE",
            decision=watchlist_reason or "Watchlist only — score shown, no trade.",
            reason=watchlist_reason or dual.reason,
            recent_7=refinement.recent_7,
            recent_weekday_7=refinement.recent_weekday_7,
            live_trend=refinement.live_trend,
            micro_trend=refinement.micro_trend,
            confidence_pct=min(dual.confidence, 45),
        )
        final_action = "OBSERVE"
        trade_line = (
            f"Watchlist — score only, no trade "
            f"(historical lean: {suggested_action}, score {max(dual.buy_score, dual.sell_score):.0f})"
        )
        confirmation_status = "Status: Watchlist — confirmation not required."
        marker_report = {
            "status": "watchlist",
            "passed_count": 0,
            "failed_count": 0,
            "total": 0,
            "summary": watchlist_reason or "Watchlist slot — review score and context only.",
            "markers": [],
        }
        decision = watchlist_reason or "Watchlist only — do not stake from this card."
    else:
        trade_line = _build_trade_line(final_action, refinement.action)
        confirmation_status = _build_confirmation_status(confirmation, refinement.action)
        decision = _final_decision(final_action, refinement, confirmation)
    confidence_detail = (
        f"{confidence}% ({refinement.outlook}) — "
        f"buy {dual.buy_score:.1f} / sell {dual.sell_score:.1f}, "
        f"n={sample_count} ({sample_tier_label(sample_tier)}), "
        f"score need ≥{dual.score_threshold:.0f}, session {session.id}"
    )
    if expected_value.get("expected_value") is not None:
        confidence_detail += f", EV {expected_value['expected_value']:+.2f} pips"
    if card_tier == "watchlist":
        confidence_detail += ", watchlist"

    return {
        "index": index,
        "slot": slot,
        "card_tier": card_tier,
        "watchlist_reason": watchlist_reason,
        "suggested_action": suggested_action if card_tier == "watchlist" else None,
        "session_id": session.id,
        "session_label": session.ui_label(),
        "session_strategy": session_profile.to_dict(),
        "setup_action": refinement.action,
        "final_action": final_action,
        "trade_line": trade_line,
        "entry_time": f"{slot} EAT",
        "stake_minutes": stake_minutes,
        "confidence": confidence,
        "confidence_detail": confidence_detail,
        "outlook": refinement.outlook,
        "slot_score": round(slot_score, 2),
        "buy_score": dual.buy_score,
        "sell_score": dual.sell_score,
        "sample_count": sample_count,
        "sample_tier": sample_tier,
        "sample_depth": sample_depth_progress(sample_count),
        "score_threshold": dual.score_threshold,
        "expected_value": expected_value,
        "weekday_bias": weekday_bias,
        "live_bias": live_bias,
        "live_1h_bias": live_1h_bias,
        "micro_bias": micro_bias,
        "reason": reason,
        "decision": decision,
        "confirmation_status": confirmation_status,
        "marker_report": marker_report,
        "confirmation": {
            "passed": confirmation.passed if confirmation else False,
            "mode": confirmation.selected_mode if confirmation else None,
            "early_passed": confirmation.early.passed if confirmation else False,
            "breakout_passed": confirmation.breakout.passed if confirmation else False,
            "checks": [{"label": m["label"], "passed": m["status"] == "passed"} for m in checks],
        },
        "user_feedback": None,
    }


def _build_trade_line(final_action: str, setup_action: str) -> str:
    if final_action == "BUY":
        return "Trade: BUY (go long EUR/USD)"
    if final_action == "SELL":
        return "Trade: SELL (go short EUR/USD)"
    if setup_action in {"BUY", "SELL"}:
        return f"Trade: OBSERVE (setup suggested {setup_action}, confirmation not met)"
    return "Trade: OBSERVE (no stake yet)"


def _build_confirmation_status(confirmation, setup_action: str) -> str:
    if setup_action not in {"BUY", "SELL"}:
        return "Status: No confirmation required (observe-only slot)."
    if confirmation is None:
        return "Status: Confirmation not available."
    if confirmation.passed:
        mode = getattr(confirmation, "selected_mode", None) or "standard"
        return f"Status: CONFIRMED for {setup_action} ({mode} mode)."
    early = getattr(confirmation, "early", None)
    breakout = getattr(confirmation, "breakout", None)
    if early and breakout:
        return (
            f"Status: NOT CONFIRMED — early {'pass' if early.passed else 'fail'}, "
            f"breakout {'pass' if breakout.passed else 'fail'}."
        )
    return f"Status: NOT CONFIRMED - wait for setup ({setup_action} blocked)."


def _decision_for_action(action: str) -> str:
    if action == "BUY":
        return "observe first; trade only if live candle confirms upward movement."
    if action == "SELL":
        return "observe first; trade only if live candle confirms downward movement."
    return "no clear edge at this time; watch price action and skip if volatility is weak."


def _final_decision(final_action, refinement, confirmation) -> str:
    if final_action in {"BUY", "SELL"} and confirmation and confirmation.passed:
        hold = "buy" if final_action == "BUY" else "sell"
        return (
            f"Confirmation passed - you may {final_action} at the entry time and hold "
            f"for the suggested duration if the live candle still supports the {hold} side."
        )
    if final_action == "OBSERVE" and confirmation and not confirmation.passed:
        return (
            "Historical setup exists, but live confirmation failed - wait until all "
            "confirmation checks pass before staking."
        )
    return refinement.decision

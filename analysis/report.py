from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import config
from analysis.confirmation import evaluate_confirmation, format_confirmation_lines
from analysis.metrics import analyze_daily_sessions, summarize_by_weekday
from analysis.recent import analyze_live_trend, analyze_micro_trend, refine_prediction
from analysis.utils import filter_session_candles
from analysis.windows import (
    average_holding_moves,
    best_holding_windows,
    pick_stake_duration,
    pick_top_slots,
    rank_time_windows,
    resolve_trade_action,
)


@dataclass
class DailyBrief:
    title: str
    filename: str
    content: str


def build_daily_brief(
    df: pd.DataFrame,
    now_eat: datetime | None = None,
    current_price: float | None = None,
) -> DailyBrief | None:
    if df.empty:
        return None

    now_eat = now_eat or datetime.now(ZoneInfo(config.SESSION_TZ))
    today_name = now_eat.strftime("%A")
    micro_trend = analyze_micro_trend(df)
    session_df = filter_session_candles(df)

    if session_df.empty:
        return None

    daily_df = analyze_daily_sessions(session_df)
    weekday_df = summarize_by_weekday(daily_df)
    ranked = rank_time_windows(session_df, today_name)

    if today_name not in weekday_df.index or ranked.empty:
        return None

    today_stats = weekday_df.loc[today_name]
    top_slots = pick_top_slots(ranked)
    if not top_slots:
        return None

    title = _daily_title(now_eat)
    filename = _daily_filename(now_eat)
    lines = [title, ""]

    if micro_trend:
        lines.append(
            f"Last {config.RECENT_CANDLE_COUNT * 5} Minutes ({config.RECENT_CANDLE_COUNT} candles): "
            f"{micro_trend.summary}"
        )
        lines.append("")

    lines.append(
        f"Study window: {config.STUDY_START_HOUR:02d}:{config.STUDY_START_MINUTE:02d} - "
        f"{'24:00' if config.STUDY_END_HOUR >= 24 else f'{config.STUDY_END_HOUR:02d}:{config.STUDY_END_MINUTE:02d}'} EAT (24h)"
    )
    lines.append("")

    for index, slot in enumerate(top_slots, start=1):
        if index > 1:
            lines.append("")
        lines.extend(
            _build_slot_prediction_lines(
                index=index,
                slot=slot,
                ranked=ranked,
                session_df=session_df,
                daily_df=daily_df,
                today_name=today_name,
                today_stats=today_stats,
                full_df=df,
                now_eat=now_eat,
                current_price=current_price,
            )
        )

    return DailyBrief(title=title, filename=filename, content="\n".join(lines))


def _build_slot_prediction_lines(
    index: int,
    slot: str,
    ranked: pd.DataFrame,
    session_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    today_name: str,
    today_stats: pd.Series,
    full_df: pd.DataFrame,
    now_eat: datetime,
    current_price: float | None = None,
) -> list[str]:
    slot_row = ranked.loc[slot]
    slot_score = float(slot_row["total_score"])
    holding_moves = average_holding_moves(session_df, today_name, slot)
    micro_trend = analyze_micro_trend(full_df)
    live_trend = analyze_live_trend(full_df, now_eat=now_eat)
    live_bias = live_trend.bias if live_trend and live_trend.sessions else "sideways"
    micro_bias = micro_trend.bias if micro_trend and micro_trend.sessions else "sideways"

    base_action = resolve_trade_action(
        slot_row,
        str(today_stats["bias"]),
        live_bias=live_bias,
        micro_bias=micro_bias,
    )
    if slot_score < 0.45:
        base_action = "OBSERVE"
    base_decision = _decision_for_action(base_action)

    stake_minutes, stake_note = pick_stake_duration(holding_moves, base_action)
    refinement = refine_prediction(
        base_action,
        base_decision,
        today_name,
        today_stats,
        daily_df,
        full_df,
        now_eat=now_eat,
        slot_score=slot_score,
    )

    if refinement.action in {"BUY", "SELL"}:
        stake_minutes, stake_note = pick_stake_duration(holding_moves, refinement.action)

    confirmation = evaluate_confirmation(full_df, refinement.action, current_price)
    final_action = refinement.action
    if confirmation:
        final_action = confirmation.final_action

    reason = refinement.reason
    if stake_note and final_action in {"BUY", "SELL"}:
        reason = f"{reason.rstrip('.')}; {stake_note}"
    if confirmation and not confirmation.passed and refinement.action in {"BUY", "SELL"}:
        reason = f"{reason.rstrip('.')}; {confirmation.summary}"

    if final_action == "BUY":
        trade_line = "Trade: BUY (go long EUR/USD)"
    elif final_action == "SELL":
        trade_line = "Trade: SELL (go short EUR/USD)"
    else:
        trade_line = "Trade: OBSERVE (no stake yet)"
        if refinement.action in {"BUY", "SELL"}:
            trade_line = (
                f"Trade: OBSERVE (setup suggested {refinement.action}, confirmation not met)"
            )

    lines = [
        f"--- Prediction {index}: {slot} EAT ---",
        trade_line,
        f"Entry Time: {slot} EAT",
        f"Stake Duration: {stake_minutes} minutes",
        f"Confidence: {refinement.confidence_pct}%",
        f"Outlook: {refinement.outlook}",
    ]
    lines.extend(format_confirmation_lines(confirmation))
    lines.extend(
        [
            f"Reason: {reason}",
            f"Decision: {_final_decision(final_action, refinement, confirmation)}",
        ]
    )
    return lines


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


def _decision_for_action(action: str) -> str:
    if action == "BUY":
        return "observe first; trade only if live candle confirms upward movement."
    if action == "SELL":
        return "observe first; trade only if live candle confirms downward movement."
    return "no clear edge at this time; watch price action and skip if volatility is weak."


def build_report(
    df: pd.DataFrame,
    latest_candle: dict | None = None,
    include_brief: bool = False,
) -> str:
    if df.empty:
        return (
            "EUR/USD Daily Info Report\n"
            "No session candles found in SQLite for the last 30 days.\n"
            "Run: python main.py fetch\n"
        )

    session_df = filter_session_candles(df)
    daily_df = analyze_daily_sessions(session_df)
    weekday_df = summarize_by_weekday(daily_df)

    now_eat = datetime.now(ZoneInfo(config.SESSION_TZ))
    today_name = now_eat.strftime("%A")
    today_stats = weekday_df.loc[today_name] if today_name in weekday_df.index else None
    ranked = rank_time_windows(session_df, today_name)
    best_slot = ranked.index[0] if not ranked.empty else None
    holding_windows = (
        best_holding_windows(session_df, today_name, best_slot) if best_slot else {}
    )
    refinement = None
    if today_stats is not None and not ranked.empty:
        refinement = refine_prediction(
            *_recommended_action(
                today_stats, average_holding_moves(session_df, today_name, best_slot)
            ),
            today_name,
            today_stats,
            daily_df,
            df,
            now_eat=now_eat,
            slot_score=float(ranked.iloc[0]["total_score"]),
        )
    brief = build_daily_brief(df, now_eat=now_eat) if include_brief else None

    sections = []
    if brief:
        sections.extend([brief.content, "", "=" * 40, ""])

    sections.extend(
        [
            "EUR/USD Daily Info Report",
            f"Generated: {now_eat.strftime('%Y-%m-%d %H:%M')} EAT",
            f"Analysis window: last {config.ANALYSIS_DAYS} days",
            f"Recent check window: last {config.RECENT_DAYS} days + live {config.LIVE_TREND_HOURS}-hour trend",
            f"Study window: {config.STUDY_START_HOUR:02d}:{config.STUDY_START_MINUTE:02d} - "
            f"{'24:00' if config.STUDY_END_HOUR >= 24 else f'{config.STUDY_END_HOUR:02d}:{config.STUDY_END_MINUTE:02d}'} EAT | "
            f"Top {config.TOP_PREDICTIONS} slots (any time in window)",
            "",
            _recent_context_section(refinement),
            _today_section(today_name, today_stats, ranked, holding_windows),
            "",
            _summary_section(daily_df, weekday_df),
            "",
            _validation_section(latest_candle),
            "",
            "Risk note:",
            "Informational only. Confirm with current candle direction before acting.",
            "Skip the session if volatility is unusually low or major EUR/USD news is expected.",
            "Compare completed candles against TradingView symbol "
            f"{config.TRADINGVIEW_SYMBOL}.",
        ]
    )
    return "\n".join(sections)


def save_daily_report(brief: DailyBrief) -> Path:
    daily_dir = config.REPORTS_DIR / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    brief_path = daily_dir / brief.filename
    brief_path.write_text(brief.content, encoding="utf-8")
    return brief_path


def _recommended_action(
    today_stats: pd.Series,
    holding_moves: dict[int, float],
) -> tuple[str, str]:
    bias = today_stats["bias"]
    reversal_rate = float(today_stats["reversal_rate"])
    net_move = float(today_stats["avg_net_move_pips"])
    hold_5 = holding_moves.get(5, 0.0)

    if bias == "bullish" and net_move >= 3 and hold_5 > 0 and reversal_rate < 0.5:
        action = "BUY"
        decision = "observe first; trade only if live candle confirms upward movement."
    elif bias == "bearish" and net_move <= -3 and hold_5 < 0 and reversal_rate < 0.5:
        action = "SELL"
        decision = "observe first; trade only if live candle confirms downward movement."
    elif bias == "bullish" and net_move > 0:
        action = "BUY"
        decision = "observe first; trade only if live candle confirms upward movement."
    elif bias == "bearish" and net_move < 0:
        action = "SELL"
        decision = "observe first; trade only if live candle confirms downward movement."
    else:
        action = "OBSERVE"
        decision = "no clear edge today; watch price action and skip if volatility is weak."

    if reversal_rate >= 0.5:
        decision = (
            "high reversal risk on this weekday; observe first and only act if the live "
            "candle strongly confirms direction."
        )

    return action, decision


def _best_hold_and_reason(
    weekday: str,
    today_stats: pd.Series,
    holding_moves: dict[int, float],
) -> tuple[int, str]:
    bias = today_stats["bias"]
    move_5 = holding_moves.get(5, 0.0)
    move_10 = holding_moves.get(10, move_5)
    move_15 = holding_moves.get(15, move_10)

    if not holding_moves:
        return 10, f"{bias} {weekday} bias from the last {config.ANALYSIS_DAYS} days."

    if bias == "bullish":
        weak_follow_through = move_10 < move_5 * 0.6
        best_hold = 5 if weak_follow_through else max(holding_moves, key=lambda m: holding_moves[m])
        reason = f"{bias} {weekday} bias"
        if weak_follow_through:
            reason += ", but 10-minute follow-through is weak."
        elif move_15 < move_10:
            reason += ", with follow-through fading after 10 minutes."
        else:
            reason += f", with average {best_hold}-minute follow-through of {holding_moves[best_hold]:+.1f} pips."
    elif bias == "bearish":
        weak_follow_through = move_10 > move_5 * 0.6
        best_hold = 5 if weak_follow_through else min(holding_moves, key=lambda m: holding_moves[m])
        reason = f"{bias} {weekday} bias"
        if weak_follow_through:
            reason += ", but 10-minute follow-through is weak."
        else:
            reason += f", with average {best_hold}-minute follow-through of {holding_moves[best_hold]:+.1f} pips."
    else:
        best_hold = 5
        reason = f"mixed {weekday} signals; shortest hold window is safest."

    return best_hold, reason


def _daily_title(dt: datetime) -> str:
    return f"{dt.strftime('%A')} {dt.day}/{dt.month}/{dt.year}"


def _daily_filename(dt: datetime) -> str:
    return f"{dt.strftime('%A')} {dt.day}-{dt.month}-{dt.year}.txt"


def _recent_context_section(refinement) -> str:
    if refinement is None:
        return "Recent trend check: not enough data."

    lines = [
        "Recent Trend Check",
        f"Prediction outlook: {refinement.outlook}",
    ]
    if refinement.recent_7:
        lines.append(f"- Recent {config.RECENT_DAYS} days: {refinement.recent_7.summary}")
    if refinement.recent_weekday_7:
        lines.append(f"- Recent same-weekday ({config.RECENT_DAYS}d): {refinement.recent_weekday_7.summary}")
    if refinement.live_trend:
        lines.append(
            f"- Live trend ({config.LIVE_TREND_HOURS}h prior to run): {refinement.live_trend.summary}"
        )
    if refinement.micro_trend:
        lines.append(
            f"- Last {config.RECENT_CANDLE_COUNT * 5} minutes ({config.RECENT_CANDLE_COUNT} candles): "
            f"{refinement.micro_trend.summary}"
        )
    if hasattr(refinement, "confidence_pct"):
        lines.append(f"- Confidence: {refinement.confidence_pct}%")
    lines.append(
        "- Outlook meaning: IMPROVED = recent/live action supports the 30-day setup; "
        "WEAKENED/CONFLICTING = wait for confirmation before acting."
    )
    return "\n".join(lines)


def _today_section(
    today_name: str,
    today_stats: pd.Series | None,
    ranked: pd.DataFrame,
    holding_windows: dict[str, str],
) -> str:
    lines = [f"Date focus: {today_name}", ""]

    if today_stats is None or ranked.empty:
        lines.append("Not enough data yet for a ranked observation window on this weekday.")
        return "\n".join(lines)

    best_slot = ranked.index[0]
    best_row = ranked.iloc[0]
    next_slot_end = _slot_end(best_slot)

    lines.extend(
        [
            "Recommended observation/stake window:",
            f"{best_slot} - {next_slot_end} EAT",
            "",
            "Suggested holding time:",
            "See daily action brief above.",
            "",
            "Reason:",
            (
                f"In the last {config.ANALYSIS_DAYS} days, {today_name} sessions showed usable "
                f"volatility around {best_slot} EAT."
            ),
            (
                f"This slot scored {best_row['total_score']:.2f}/1.00 using volatility, "
                f"trend consistency, and reversal risk."
            ),
            "",
            "Bias:",
            f"{today_stats['bias']} bias (avg net move {today_stats['avg_net_move_pips']:+.1f} pips on {today_name}s).",
        ]
    )

    if holding_windows:
        lines.extend(["", "Holding window context:"])
        for label, detail in holding_windows.items():
            lines.append(f"- {label}: {detail}")

    return "\n".join(lines)


def _summary_section(daily_df: pd.DataFrame, weekday_df: pd.DataFrame) -> str:
    most_volatile_day = weekday_df["avg_total_range_pips"].idxmax()
    quietest_day = weekday_df["avg_total_range_pips"].idxmin()
    strongest_bull = weekday_df["avg_net_move_pips"].idxmax()
    most_reversal = weekday_df["reversal_rate"].idxmax()
    best_overall = weekday_df["avg_range_3_4_pips"].idxmax()

    lines = [
        f"Last {config.ANALYSIS_DAYS} Days EUR/USD Summary",
        "",
        f"Most volatile day: {most_volatile_day}",
        f"Quietest day: {quietest_day}",
        f"Strongest bullish bias: {strongest_bull}",
        f"Most reversal-prone day: {most_reversal}",
        "",
        "Best overall 3-4 PM window by weekday average range:",
        f"{best_overall}",
        "",
        "Weekday breakdown:",
    ]

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for day in weekday_order:
        if day not in weekday_df.index:
            continue
        row = weekday_df.loc[day]
        lines.append(
            f"- {day}: bias={row['bias']}, avg range={row['avg_total_range_pips']:.1f} pips, "
            f"reversal rate={row['reversal_rate'] * 100:.0f}%"
        )

    lines.extend(
        [
            "",
            "Caution:",
            "High volatility can cluster around 15:30 EAT on news days.",
            f"Sessions analyzed: {len(daily_df)}",
        ]
    )
    return "\n".join(lines)


def _validation_section(latest_candle: dict | None) -> str:
    lines = [
        "Data validation (Twelve Data vs TradingView):",
        f"Use TradingView symbol {config.TRADINGVIEW_SYMBOL} on 5-minute candles.",
    ]
    if not latest_candle:
        lines.append("Latest completed session candle not available from Twelve Data.")
        return "\n".join(lines)

    lines.extend(
        [
            "Latest completed session candle in database/API:",
            f"Time (EAT): {latest_candle['time_eat'][:16].replace('T', ' ')}",
            (
                f"O={latest_candle['open']:.5f} H={latest_candle['high']:.5f} "
                f"L={latest_candle['low']:.5f} C={latest_candle['close']:.5f}"
            ),
            "If these differ from TradingView by more than 2-3 pips, treat today's report with caution.",
        ]
    )
    return "\n".join(lines)


def _slot_end(slot: str) -> str:
    hour, minute = map(int, slot.split(":"))
    total = hour * 60 + minute + 5
    return f"{total // 60:02d}:{total % 60:02d}"

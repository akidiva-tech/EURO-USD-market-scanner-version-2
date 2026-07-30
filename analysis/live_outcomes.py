from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from analysis.utils import EAT, to_pips


def _slot_minutes(slot: str) -> int:
    hour, minute = map(int, slot.split(":"))
    return hour * 60 + minute


def _minutes_to_slot(total_minutes: int) -> str:
    hour = total_minutes // 60
    minute = total_minutes % 60
    return f"{hour:02d}:{minute:02d}"


def _parse_run_at(run_at: str) -> datetime:
    dt = datetime.fromisoformat(run_at)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=EAT)
    return dt.astimezone(EAT)


def _day_candles(df: pd.DataFrame, report_date: str) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(work["time_eat"]):
        work["time_eat"] = pd.to_datetime(work["time_eat"])
    if work["time_eat"].dt.tz is None:
        work["time_eat"] = work["time_eat"].dt.tz_localize(EAT)
    day = datetime.fromisoformat(report_date).date()
    return work[work["time_eat"].dt.date == day].sort_values("time_eat")


def _candle_at(day_df: pd.DataFrame, when_eat: datetime) -> pd.Series | None:
    if day_df.empty:
        return None
    target = pd.Timestamp(when_eat)
    if target.tzinfo is None:
        target = target.tz_localize(EAT)
    matches = day_df[day_df["time_eat"] == target]
    if matches.empty:
        matches = day_df[day_df["time_eat"] == target.floor("5min")]
    if matches.empty:
        return None
    return matches.iloc[-1]


def evaluate_slot_outcome(
    report_date: str,
    slot: str,
    final_action: str,
    stake_minutes: int,
    day_df: pd.DataFrame,
    now_eat: datetime | None = None,
) -> dict:
    now_eat = now_eat or datetime.now(EAT)
    action = (final_action or "OBSERVE").strip().upper()
    stake = max(int(stake_minutes or 10), 5)

    hour, minute = map(int, slot.split(":"))
    entry_time = datetime(
        datetime.fromisoformat(report_date).year,
        datetime.fromisoformat(report_date).month,
        datetime.fromisoformat(report_date).day,
        hour,
        minute,
        tzinfo=EAT,
    )
    exit_time = entry_time + timedelta(minutes=stake)

    base = {
        "slot": slot,
        "final_action": action,
        "stake_minutes": stake,
        "entry_time": entry_time.strftime("%H:%M EAT"),
        "exit_time": exit_time.strftime("%H:%M EAT"),
        "entry_price": None,
        "exit_price": None,
        "pct_gain": None,
        "mfe_pips": None,
        "mae_pips": None,
        "result": "pending",
        "result_label": "Pending",
    }

    if action not in {"BUY", "SELL"}:
        if now_eat < entry_time:
            base["result"] = "pending"
            base["result_label"] = "Pending (observe)"
        else:
            base["result"] = "inconclusive"
            base["result_label"] = "Inconclusive (observe)"
        return base

    if now_eat < entry_time:
        base["result"] = "pending"
        base["result_label"] = "Pending"
        return base

    if now_eat < exit_time:
        base["result"] = "in_progress"
        base["result_label"] = "In progress"
        return base

    entry_candle = _candle_at(day_df, entry_time)
    if entry_candle is None:
        base["result"] = "no_data"
        base["result_label"] = "No candle data"
        return base

    exit_slot_minutes = _slot_minutes(slot) + stake - 5
    exit_slot = _minutes_to_slot(exit_slot_minutes)
    exit_hour, exit_minute = map(int, exit_slot.split(":"))
    exit_candle_time = datetime(
        entry_time.year,
        entry_time.month,
        entry_time.day,
        exit_hour,
        exit_minute,
        tzinfo=EAT,
    )
    exit_candle = _candle_at(day_df, exit_candle_time)
    if exit_candle is None:
        base["result"] = "no_data"
        base["result_label"] = "No exit candle"
        return base

    entry_price = float(entry_candle["open"])
    exit_price = float(exit_candle["close"])
    base["entry_price"] = round(entry_price, 5)
    base["exit_price"] = round(exit_price, 5)

    mfe_pips, mae_pips = _excursion_pips(
        day_df=day_df,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        action=action,
    )
    base["mfe_pips"] = round(mfe_pips, 2)
    base["mae_pips"] = round(mae_pips, 2)

    if action == "BUY":
        pct_gain = (exit_price - entry_price) / entry_price * 100
    else:
        pct_gain = (entry_price - exit_price) / entry_price * 100

    base["pct_gain"] = round(pct_gain, 4)

    if pct_gain > 0:
        base["result"] = "passed"
        base["result_label"] = "Pass"
    elif pct_gain < 0:
        base["result"] = "failed"
        base["result_label"] = "Fail"
    else:
        base["result"] = "inconclusive"
        base["result_label"] = "Inconclusive (flat)"

    return base


def evaluate_snapshots(
    report_date: str,
    snapshots: list[dict],
    df: pd.DataFrame,
    now_eat: datetime | None = None,
) -> list[dict]:
    now_eat = now_eat or datetime.now(EAT)
    day_df = _day_candles(df, report_date)
    items: list[dict] = []
    for snapshot in sorted(snapshots, key=lambda row: _slot_minutes(row["slot"])):
        outcome = evaluate_slot_outcome(
            report_date=report_date,
            slot=snapshot["slot"],
            final_action=snapshot.get("final_action") or "OBSERVE",
            stake_minutes=int(snapshot.get("stake_minutes") or 10),
            day_df=day_df,
            now_eat=now_eat,
        )
        items.append({**snapshot, **outcome})
    return items


def _excursion_pips(
    day_df: pd.DataFrame,
    entry_time: datetime,
    exit_time: datetime,
    entry_price: float,
    action: str,
) -> tuple[float, float]:
    if day_df.empty:
        return 0.0, 0.0

    window = day_df[
        (day_df["time_eat"] >= pd.Timestamp(entry_time))
        & (day_df["time_eat"] <= pd.Timestamp(exit_time))
    ]
    if window.empty:
        return 0.0, 0.0

    high = float(window["high"].max())
    low = float(window["low"].min())
    if action == "BUY":
        mfe = to_pips(high - entry_price)
        mae = to_pips(entry_price - low)
    else:
        mfe = to_pips(entry_price - low)
        mae = to_pips(high - entry_price)
    return max(mfe, 0.0), max(mae, 0.0)

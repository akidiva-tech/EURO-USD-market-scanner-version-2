"""Rank market sessions by how many prediction cards typically qualify."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from analysis.history import weighted_weekday_stats
from analysis.metrics import analyze_daily_sessions
from analysis.session_analytics import build_all_session_profiles
from analysis.sessions import MARKET_SESSIONS, filter_dataframe_to_session
from analysis.slot_qualify import qualify_slots_for_hour
from analysis.windows import pick_top_slots, rank_time_windows
from db.database import load_session_candles


def main() -> None:
    now = datetime.now(ZoneInfo(config.SESSION_TZ))
    weekday = now.strftime("%A")
    df = load_session_candles()
    profiles = build_all_session_profiles(df, weekday, {}, {})

    session_stats: list[dict] = []

    for session in MARKET_SESSIONS:
        session_history = filter_dataframe_to_session(df, session)
        session_daily = analyze_daily_sessions(session_history)
        weighted = weighted_weekday_stats(session_daily, weekday)
        profile = profiles[session.id]

        hours = list(range(session.start_hour, session.end_hour if session.end_hour < 24 else 24))
        qualified_per_hour: list[int] = []

        for hour in hours:
            hour_df = session_history[session_history["time_eat"].dt.hour == hour]
            ranked = rank_time_windows(hour_df, weekday)
            if ranked.empty or weighted is None:
                qualified_per_hour.append(0)
                continue
            qualified = qualify_slots_for_hour(
                ranked=ranked,
                session=session,
                session_history=session_history,
                session_profile=profile,
                weekday=weekday,
                weighted_stats=weighted,
                live_df=df,
                as_of_eat=now,
                top_count=config.TOP_PREDICTIONS,
            )
            qualified_per_hour.append(len(qualified))

        n_hours = len(hours)
        avg_cards = sum(qualified_per_hour) / n_hours if n_hours else 0.0
        hours_with_cards = sum(1 for count in qualified_per_hour if count > 0)
        session_stats.append(
            {
                "id": session.id,
                "name": session.name,
                "min_score": session.min_score,
                "conservative": session.conservative,
                "hours": n_hours,
                "avg_cards_per_hour": round(avg_cards, 2),
                "max_cards_in_hour": max(qualified_per_hour) if qualified_per_hour else 0,
                "hours_with_cards": hours_with_cards,
                "total_cards_full_session": sum(qualified_per_hour),
                "pct_hours_with_cards": round(100 * hours_with_cards / n_hours, 1) if n_hours else 0,
            }
        )

    session_stats.sort(
        key=lambda row: (-row["avg_cards_per_hour"], -row["total_cards_full_session"])
    )

    print(f"Weekday: {weekday} | Live as-of: {now.strftime('%H:%M EAT')}")
    print()
    header = (
        f"{'Rank':<5} {'Sess':<5} {'Session name':<22} {'Min':<5} "
        f"{'Avg/hr':<7} {'Max/hr':<7} {'Hrs w/cards':<12} {'Total':<6} {'Notes'}"
    )
    print(header)
    print("-" * len(header))
    for rank, row in enumerate(session_stats, start=1):
        hrs = f"{row['hours_with_cards']}/{row['hours']}"
        notes = "conservative" if row["conservative"] else ""
        print(
            f"{rank:<5} {row['id']:<5} {row['name']:<22} {row['min_score']:<5} "
            f"{row['avg_cards_per_hour']:<7} {row['max_cards_in_hour']:<7} "
            f"{hrs:<12} {row['total_cards_full_session']:<6} {notes}"
        )
    print()
    print("Avg/hr = mean qualified cards when viewing one hour in that session.")
    print("Total = cards if you run the full session window (all hours).")
    print(f"Max per hour is capped at TOP_PREDICTIONS = {config.TOP_PREDICTIONS}.")


if __name__ == "__main__":
    main()

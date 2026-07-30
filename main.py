from __future__ import annotations

import argparse
import sys
from datetime import datetime

import config
from analysis.report import build_daily_brief, build_report, save_daily_report
from analysis.utils import fetch_date_range
from db.database import init_db, load_session_candles


def cmd_init() -> None:
    init_db()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Database ready at {config.DB_PATH}")


def cmd_fetch() -> None:
    from fetch.twelvedata_client import TwelveDataFetcher

    init_db()
    start_utc, end_utc = fetch_date_range()
    fetcher = TwelveDataFetcher()
    count = fetcher.fetch_and_store(start_utc, end_utc)
    print(f"Fetch complete. Upserted {count} session candle rows.")


def cmd_report(save: bool = True) -> str:
    init_db()
    df = load_session_candles()

    latest_candle = None
    if not df.empty:
        last = df.iloc[-1]
        latest_candle = {
            "time_eat": last["time_eat"].isoformat()
            if hasattr(last["time_eat"], "isoformat")
            else str(last["time_eat"]),
            "open": float(last["open"]),
            "high": float(last["high"]),
            "low": float(last["low"]),
            "close": float(last["close"]),
        }

    if config.TWELVE_DATA_API_KEY:
        try:
            from fetch.twelvedata_client import TwelveDataFetcher

            api_candle = TwelveDataFetcher().latest_completed_candle()
            if api_candle:
                latest_candle = api_candle
        except Exception as exc:
            print(f"Note: live Twelve Data validation skipped ({exc})")

    report = build_report(df, latest_candle)
    current_price = float(latest_candle["close"]) if latest_candle else None
    brief = build_daily_brief(df, current_price=current_price)

    if brief:
        print(brief.content)
    else:
        print(report)

    if save:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        if brief:
            brief_path = save_daily_report(brief)
            print(f"\nSaved daily brief to {brief_path}")
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = config.REPORTS_DIR / f"eurusd_report_{stamp}.txt"
            report_path.write_text(report, encoding="utf-8")
            print(f"\nSaved report to {report_path}")

    return report


def cmd_run() -> None:
    cmd_fetch()
    cmd_report()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="EUR/USD informative trend system (Twelve Data + SQLite)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Create SQLite schema and folders")
    subparsers.add_parser("fetch", help="Fetch Twelve Data 5-min candles (24h EAT)")
    report_parser = subparsers.add_parser("report", help="Generate report from stored candles")
    report_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print report only; do not write to reports/",
    )
    subparsers.add_parser("run", help="Fetch latest data and generate report")
    subparsers.add_parser("web", help="Start the web dashboard on http://127.0.0.1:5000")

    args = parser.parse_args()

    if args.command == "init":
        cmd_init()
    elif args.command == "fetch":
        cmd_fetch()
    elif args.command == "report":
        cmd_report(save=not args.no_save)
    elif args.command == "run":
        cmd_run()
    elif args.command == "web":
        from web.app import app

        init_db()
        app.run(host="127.0.0.1", port=5000, debug=False)
    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

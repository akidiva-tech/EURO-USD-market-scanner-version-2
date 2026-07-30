import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
DB_PATH = DATA_DIR / "eurusd.db"

# Analysis timezone and lookback
SESSION_TZ = "Africa/Nairobi"
ANALYSIS_DAYS = 30
ANALYSIS_DAYS_90 = 90
ANALYSIS_DAYS_180 = 180
RECENT_DAYS = 7
LIVE_TREND_HOURS = 12
LIVE_TREND_1H = 1
RECENT_CANDLE_COUNT = 3

# V2: progressive sample depth (ramps toward full standards at 12+ / 20+)
MIN_SLOT_SAMPLES = 5
SAMPLE_TIER_DEVELOPING_MAX = 7
SAMPLE_TIER_LOW_MAX = 11
SAMPLE_TIER_USABLE_MAX = 19
SAMPLE_TIER_TARGET = 12
SAMPLE_TIER_STRONG_MIN = 20
SAMPLE_TIER_DEVELOPING_CONFIDENCE_CAP = 28
SAMPLE_TIER_LOW_CONFIDENCE_CAP = 35
SAMPLE_TIER_STRONG_CONFIDENCE_BOOST = 8
# Score threshold relaxes with thin history; tightens to session.min_score at 12+
SAMPLE_TIER_DEVELOPING_SCORE_RELAX = 10
SAMPLE_TIER_LOW_SCORE_RELAX = 5
SAMPLE_TIER_STRONG_SCORE_BONUS = -3

# Learning multiplier requires this many completed BUY/SELL outcomes per session
MIN_LEARNING_PREDICTIONS = 30

# V2: weighted history blend (must sum to 1.0) — per V2 spec
HISTORY_WEIGHT_7D = 0.50
HISTORY_WEIGHT_30D = 0.30
HISTORY_WEIGHT_90D = 0.15
HISTORY_WEIGHT_180D = 0.05

# V2: live filter weights (shorter horizons weighted higher)
LIVE_WEIGHT_15M = 28
LIVE_WEIGHT_1H = 22
LIVE_WEIGHT_12H = 12
LIVE_WEIGHT_WEEKDAY = 18

# Allowed study bounds (EAT). Full calendar day — any hour the user picks must fall in this range.
TRADING_START_HOUR = 0
TRADING_START_MINUTE = 0
TRADING_END_HOUR = 24
TRADING_END_MINUTE = 0

# Default study window for CLI/batch reports (full day). Web UI defaults to the current hour.
STUDY_START_HOUR = TRADING_START_HOUR
STUDY_START_MINUTE = TRADING_START_MINUTE
STUDY_END_HOUR = TRADING_END_HOUR
STUDY_END_MINUTE = TRADING_END_MINUTE

TOP_PREDICTIONS = 5
MIN_SLOT_GAP_MINUTES = 5
REVERSAL_RANGE_MULTIPLIER = 1.5

SESSION_START_HOUR = STUDY_START_HOUR
SESSION_END_HOUR = STUDY_END_HOUR

SYMBOL = "EUR/USD"
INTERVAL = "5min"
TRADINGVIEW_SYMBOL = "FX:EURUSD"

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "")
TWELVE_DATA_BASE_URL = "https://api.twelvedata.com/time_series"
TWELVE_DATA_OUTPUT_SIZE = 5000
TWELVE_DATA_CHUNK_DAYS = 14
TWELVE_DATA_MIN_REQUEST_INTERVAL = 8
TWELVE_DATA_INCREMENTAL_OVERLAP_DAYS = 2

# Borderline scores within this many points of threshold still qualify as watchlist slots
SCORE_QUALIFY_SOFT_MARGIN = 4

# Rolling live window: show slots from (now - back) through (now + ahead)
ROLLING_WINDOW_BACK_MINUTES = 5
ROLLING_WINDOW_AHEAD_MINUTES = 55

# Background candle refresh interval for the web dashboard (minutes)
CANDLE_AUTO_REFRESH_MINUTES = 20

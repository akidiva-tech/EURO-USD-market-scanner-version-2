CREATE TABLE IF NOT EXISTS candles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_utc TEXT NOT NULL UNIQUE,
    time_eat TEXT NOT NULL,
    session_date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER,
    complete INTEGER NOT NULL DEFAULT 1,
    fetched_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candles_session_date ON candles(session_date);
CREATE INDEX IF NOT EXISTS idx_candles_time_eat ON candles(time_eat);

CREATE TABLE IF NOT EXISTS fetch_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_at TEXT NOT NULL,
    candles_added INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    message TEXT
);

CREATE TABLE IF NOT EXISTS prediction_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_date TEXT NOT NULL,
    slot TEXT NOT NULL,
    study_window TEXT NOT NULL,
    setup_action TEXT,
    final_action TEXT,
    weekday_bias TEXT,
    live_bias TEXT,
    micro_bias TEXT,
    system_confirmed INTEGER NOT NULL DEFAULT 0,
    user_result TEXT NOT NULL CHECK (user_result IN ('passed', 'failed')),
    recorded_at TEXT NOT NULL,
    UNIQUE(report_date, slot, study_window)
);

CREATE INDEX IF NOT EXISTS idx_feedback_report_date ON prediction_feedback(report_date);

CREATE TABLE IF NOT EXISTS prediction_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_date TEXT NOT NULL,
    study_window TEXT NOT NULL,
    run_at TEXT NOT NULL,
    settings_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_prediction_runs_day_window
    ON prediction_runs(report_date, study_window, run_at);

CREATE TABLE IF NOT EXISTS prediction_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    slot TEXT NOT NULL,
    setup_action TEXT,
    final_action TEXT,
    stake_minutes INTEGER NOT NULL DEFAULT 10,
    confidence INTEGER,
    system_confirmed INTEGER NOT NULL DEFAULT 0,
    session_id TEXT,
    buy_score REAL,
    sell_score REAL,
    sample_count INTEGER,
    outcome_result TEXT,
    pct_gain REAL,
    mfe_pips REAL,
    mae_pips REAL,
    confirmation_mode TEXT,
    FOREIGN KEY (run_id) REFERENCES prediction_runs(id) ON DELETE CASCADE,
    UNIQUE(run_id, slot)
);

CREATE INDEX IF NOT EXISTS idx_prediction_snapshots_run ON prediction_snapshots(run_id);

//! `SQLite` WAL schema, pragmas, dirty-tracking triggers, and checked integer boundary helpers
//! for [`crate::StatsStore`].

use rusqlite::{Connection, params};

use crate::error::StatsError;

/// Current schema version stored in `stats_meta`.
pub(crate) const STATS_SCHEMA_VERSION: u32 = 1;

/// Configure `SQLite` durability, WAL, foreign-key, and contention pragmas.
pub(crate) fn configure_pragmas(conn: &Connection, file_backed: bool) -> Result<(), StatsError> {
    conn.busy_timeout(std::time::Duration::from_millis(5_000))
        .map_err(|err| StatsError::from_sqlite(&err))?;

    if file_backed {
        let mode: String = conn
            .query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))
            .map_err(|err| StatsError::from_sqlite(&err))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(StatsError::storage(format!(
                "expected SQLite WAL journal_mode, got `{mode}`"
            )));
        }
        conn.execute_batch("PRAGMA synchronous = FULL;")
            .map_err(|err| StatsError::from_sqlite(&err))?;
    }

    conn.execute_batch(
        "PRAGMA foreign_keys = ON;
         PRAGMA temp_store = MEMORY;",
    )
    .map_err(|err| StatsError::from_sqlite(&err))
}

/// Initialize or validate the stats schema, indexes, and dirty-marking rollup triggers.
pub(crate) fn initialize_schema(conn: &Connection) -> Result<(), StatsError> {
    conn.execute_batch(SCHEMA_SQL)
        .map_err(|err| StatsError::from_sqlite(&err))?;

    let stored: Option<String> = conn
        .query_row(
            "SELECT value FROM stats_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .ok();

    match stored {
        None => {
            conn.execute(
                "INSERT INTO stats_meta (key, value) VALUES ('schema_version', ?1)",
                params![STATS_SCHEMA_VERSION.to_string()],
            )
            .map_err(|err| StatsError::from_sqlite(&err))?;
        }
        Some(raw) => {
            let parsed: u32 = raw.parse().map_err(|_| {
                StatsError::storage(format!("corrupted stats schema_version `{raw}`"))
            })?;
            if parsed != STATS_SCHEMA_VERSION {
                return Err(StatsError::storage(format!(
                    "unsupported stats schema_version {parsed} (expected {STATS_SCHEMA_VERSION})"
                )));
            }
        }
    }

    Ok(())
}

/// Convert `u64` to `SQLite` signed `i64` fail-closed (`CS-36`).
pub(crate) fn u64_to_i64(value: u64, context: &'static str) -> Result<i64, StatsError> {
    i64::try_from(value).map_err(|_| StatsError::NumericOverflow { context })
}

/// Convert `u128` to `SQLite` signed `i64` fail-closed (`CS-36`).
pub(crate) fn u128_to_i64(value: u128, context: &'static str) -> Result<i64, StatsError> {
    i64::try_from(value).map_err(|_| StatsError::NumericOverflow { context })
}

/// Convert non-negative `SQLite` `i64` to `u64` fail-closed (`CS-36`).
pub(crate) fn i64_to_u64(value: i64, context: &'static str) -> Result<u64, StatsError> {
    u64::try_from(value).map_err(|_| StatsError::NumericOverflow { context })
}

/// Convert non-negative `SQLite` `i64` to `u128` fail-closed (`CS-36`).
pub(crate) fn i64_to_u128(value: i64, context: &'static str) -> Result<u128, StatsError> {
    u128::try_from(value).map_err(|_| StatsError::NumericOverflow { context })
}

const SCHEMA_SQL: &str = r"
CREATE TABLE IF NOT EXISTS stats_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    session_id INTEGER NOT NULL,
    record_id TEXT NOT NULL,
    turn_id INTEGER NOT NULL,
    project TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    agent_role TEXT NOT NULL,
    timestamp_unix_ms INTEGER NOT NULL,
    duration_ms INTEGER,
    ttft_ms INTEGER,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_input_micro_usd INTEGER NOT NULL,
    cost_output_micro_usd INTEGER NOT NULL,
    cost_cache_read_micro_usd INTEGER NOT NULL,
    cost_cache_write_micro_usd INTEGER NOT NULL,
    cost_total_micro_usd INTEGER NOT NULL,
    cost_uncached_input_micro_usd INTEGER NOT NULL,
    cost_unpriced INTEGER NOT NULL,
    reported_aiu_nano INTEGER,
    aiu_missing INTEGER NOT NULL,
    normalized_aiu_nano INTEGER NOT NULL,
    finish_reason TEXT NOT NULL,
    is_error INTEGER NOT NULL,
    error_summary TEXT,
    PRIMARY KEY (session_id, record_id)
);

CREATE INDEX IF NOT EXISTS idx_turns_ts ON turns(timestamp_unix_ms);
CREATE INDEX IF NOT EXISTS idx_turns_project_ts ON turns(project, timestamp_unix_ms);
CREATE INDEX IF NOT EXISTS idx_turns_provider_model_ts ON turns(provider, model, timestamp_unix_ms);
CREATE INDEX IF NOT EXISTS idx_turns_session_ts ON turns(session_id, timestamp_unix_ms);

CREATE TABLE IF NOT EXISTS tool_calls (
    session_id INTEGER NOT NULL,
    call_id INTEGER NOT NULL,
    turn_id INTEGER NOT NULL,
    record_id TEXT NOT NULL,
    project TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    timestamp_unix_ms INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    args_bytes INTEGER NOT NULL,
    result_bytes INTEGER NOT NULL,
    succeeded INTEGER NOT NULL,
    error_code TEXT,
    PRIMARY KEY (session_id, call_id)
);

CREATE INDEX IF NOT EXISTS idx_tool_calls_ts ON tool_calls(timestamp_unix_ms);
CREATE INDEX IF NOT EXISTS idx_tool_calls_tool_ts ON tool_calls(tool_name, timestamp_unix_ms);
CREATE INDEX IF NOT EXISTS idx_tool_calls_project_ts ON tool_calls(project, timestamp_unix_ms);
CREATE INDEX IF NOT EXISTS idx_tool_calls_session_ts ON tool_calls(session_id, timestamp_unix_ms);

CREATE TABLE IF NOT EXISTS hourly_turn_rollups (
    bucket_ms INTEGER NOT NULL,
    project TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    agent_role TEXT NOT NULL,
    turn_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_input_micro_usd INTEGER NOT NULL,
    cost_output_micro_usd INTEGER NOT NULL,
    cost_cache_read_micro_usd INTEGER NOT NULL,
    cost_cache_write_micro_usd INTEGER NOT NULL,
    cost_total_micro_usd INTEGER NOT NULL,
    cost_uncached_input_micro_usd INTEGER NOT NULL,
    unpriced_turns INTEGER NOT NULL,
    reported_aiu_nano INTEGER NOT NULL,
    reported_aiu_turns INTEGER NOT NULL,
    aiu_missing_turns INTEGER NOT NULL,
    normalized_aiu_nano INTEGER NOT NULL,
    duration_sum_ms INTEGER NOT NULL,
    duration_count INTEGER NOT NULL,
    ttft_sum_ms INTEGER NOT NULL,
    ttft_count INTEGER NOT NULL,
    tps_output_tokens INTEGER NOT NULL,
    tps_duration_ms INTEGER NOT NULL,
    first_ts_ms INTEGER NOT NULL,
    last_ts_ms INTEGER NOT NULL,
    PRIMARY KEY (bucket_ms, project, provider, model, agent_role)
);

CREATE INDEX IF NOT EXISTS idx_hourly_turns_project ON hourly_turn_rollups(project, bucket_ms);
CREATE INDEX IF NOT EXISTS idx_hourly_turns_provider_model ON hourly_turn_rollups(provider, model, bucket_ms);

CREATE TABLE IF NOT EXISTS hourly_tool_rollups (
    bucket_ms INTEGER NOT NULL,
    project TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    call_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    duration_sum_ms INTEGER NOT NULL,
    duration_max_ms INTEGER NOT NULL,
    args_bytes INTEGER NOT NULL,
    result_bytes INTEGER NOT NULL,
    last_used_ms INTEGER NOT NULL,
    PRIMARY KEY (bucket_ms, project, provider, model, tool_name)
);

CREATE INDEX IF NOT EXISTS idx_hourly_tools_tool ON hourly_tool_rollups(tool_name, bucket_ms);
CREATE INDEX IF NOT EXISTS idx_hourly_tools_project ON hourly_tool_rollups(project, bucket_ms);

CREATE TABLE IF NOT EXISTS session_rollups (
    session_id INTEGER PRIMARY KEY,
    project TEXT NOT NULL,
    first_ts_ms INTEGER NOT NULL,
    last_ts_ms INTEGER NOT NULL,
    turn_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    tool_call_count INTEGER NOT NULL,
    tool_error_count INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost_total_micro_usd INTEGER NOT NULL,
    unpriced_turns INTEGER NOT NULL,
    reported_aiu_nano INTEGER NOT NULL,
    reported_aiu_turns INTEGER NOT NULL,
    aiu_missing_turns INTEGER NOT NULL,
    normalized_aiu_nano INTEGER NOT NULL,
    duration_sum_ms INTEGER NOT NULL,
    tool_duration_sum_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_session_rollups_project_ts ON session_rollups(project, last_ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_session_rollups_last_ts ON session_rollups(last_ts_ms DESC);

CREATE TABLE IF NOT EXISTS rollup_dirty_hours (
    bucket_ms INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS rollup_dirty_sessions (
    session_id INTEGER PRIMARY KEY
);

CREATE TRIGGER IF NOT EXISTS trg_turns_after_insert
AFTER INSERT ON turns
BEGIN
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (NEW.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (NEW.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT NEW.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = NEW.session_id
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_after_update
AFTER UPDATE ON turns
BEGIN
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (OLD.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (OLD.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (NEW.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (NEW.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT OLD.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = OLD.session_id
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT NEW.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = NEW.session_id
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_after_delete
AFTER DELETE ON turns
BEGIN
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (OLD.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (OLD.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT OLD.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = OLD.session_id
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_tool_calls_after_insert
AFTER INSERT ON tool_calls
BEGIN
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (NEW.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (NEW.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT NEW.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = NEW.session_id
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_tool_calls_after_update
AFTER UPDATE ON tool_calls
BEGIN
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (OLD.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (OLD.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (NEW.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (NEW.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT OLD.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = OLD.session_id
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT NEW.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = NEW.session_id
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_tool_calls_after_delete
AFTER DELETE ON tool_calls
BEGIN
    INSERT INTO rollup_dirty_hours (bucket_ms)
    SELECT (OLD.timestamp_unix_ms / 3600000) * 3600000
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_hours
        WHERE bucket_ms = (OLD.timestamp_unix_ms / 3600000) * 3600000
    );
    INSERT INTO rollup_dirty_sessions (session_id)
    SELECT OLD.session_id
    WHERE NOT EXISTS (
        SELECT 1 FROM rollup_dirty_sessions WHERE session_id = OLD.session_id
    );
END;
";

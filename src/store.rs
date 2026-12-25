//! Cross-session `SQLite` WAL usage rollup store (`StatsStore`).
//!
//! Stores per-turn and per-tool-call telemetry inside a hardened private directory (`0o700` dir,
//! `0o600` database and WAL/SHM/journal sidecars on Unix; owner-only ACLs on Windows), maintains
//! trigger-backed hourly and session rollups, and computes exact checked `u128` USD and AIU
//! aggregates across models, providers, projects, tools, sessions, and time series.

pub(crate) mod calendar;
mod database_file;
mod plan;
mod queries;
mod refresh;
mod schema;
mod tool_session_queries;
mod types;

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use oms_contracts::{ProviderFinishReason, SessionId};
use oms_platform_user::data_home;
use rusqlite::{Connection, OpenFlags, Transaction, TransactionBehavior, params};
pub use tool_session_queries::format_stats_summary_text;
pub use types::{
    AgentRole, BASIS_POINTS_DENOM, DashboardSnapshot, MAX_ERROR_SUMMARY_BYTES as MAX_ERROR_BYTES,
    ModelBreakdown, ProjectBreakdown, ProviderBreakdown, RollupRefreshReport, SessionRollup,
    StatsFilter, TimeGranularity, TimeRange, TimeSeriesBucket, ToolBreakdown, ToolCallRecord,
    TurnUsageRecord, UsageRollup,
};

use crate::{
    aiu::{AiuNormalizationPolicy, AiuReport},
    error::StatsError,
    redact::redact_and_cap,
    store::{
        database_file::{harden_sqlite_db_files, prepare_private_sqlite_path},
        plan::MAX_SESSION_LIST_LIMIT,
        queries::{
            query_by_model_conn, query_by_project_conn, query_by_provider_conn, query_overall_conn,
            query_time_series_conn,
        },
        refresh::refresh_dirty_rollups_tx,
        schema::{configure_pragmas, initialize_schema, u64_to_i64, u128_to_i64},
        tool_session_queries::{query_by_tool_conn, query_session_by_id_conn, query_sessions_conn},
        types::{MAX_ERROR_SUMMARY_BYTES, finish_reason_as_str},
    },
};

/// Maximum number of turn or tool records accepted in a single batch write (`CS-37`).
pub const MAX_INGEST_BATCH_LEN: usize = 10_000;

/// Default relative filename under the user's private OMS data directory.
pub const DEFAULT_STATS_DB_FILENAME: &str = "stats.db";

/// Return the default private file path for the cross-session stats database
/// (`<data_home>/oms/stats.db`).
pub fn default_stats_db_path() -> Result<PathBuf, StatsError> {
    let base = data_home().ok_or_else(|| {
        StatsError::io("unable to resolve current user's data directory for stats.db")
    })?;
    Ok(base.join("oms").join(DEFAULT_STATS_DB_FILENAME))
}

/// Durable `SQLite` WAL cross-session usage and rollup store.
///
/// Cloning [`StatsStore`] shares the same guarded connection handle. Call [`StatsStore::close`]
/// (or drop all clones) before deleting the backing directory on Windows so `SQLite` releases
/// file locks cleanly.
#[derive(Clone)]
pub struct StatsStore {
    conn: Arc<Mutex<Option<Connection>>>,
    aiu_policy: AiuNormalizationPolicy,
    db_path: Option<PathBuf>,
}

impl fmt::Debug for StatsStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatsStore")
            .field("file_backed", &self.db_path.is_some())
            .field("aiu_policy", &self.aiu_policy)
            .finish_non_exhaustive()
    }
}

impl StatsStore {
    /// Open or create a durable file-backed `SQLite` WAL stats store at `path` with the default
    /// [`AiuNormalizationPolicy`].
    ///
    /// Refuses symlinked or non-regular database files, sidecars, or parent directories, creates
    /// missing private parents (`0o700` on Unix / owner-only ACLs on Windows), creates and
    /// restricts the DB and WAL/SHM/journal sidecars (`0o600` on Unix), and enables
    /// `PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StatsError> {
        Self::open_with_policy(path, AiuNormalizationPolicy::default())
    }

    /// Open or create a durable file-backed `SQLite` WAL stats store with an explicit
    /// [`AiuNormalizationPolicy`].
    pub fn open_with_policy(
        path: impl AsRef<Path>,
        aiu_policy: AiuNormalizationPolicy,
    ) -> Result<Self, StatsError> {
        aiu_policy.validate()?;
        let path = path.as_ref();
        prepare_private_sqlite_path(path)?;

        let mut conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;

        configure_pragmas(&conn, true)?;
        initialize_schema(&mut conn)?;
        harden_sqlite_db_files(path)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(Some(conn))),
            aiu_policy,
            db_path: Some(path.to_path_buf()),
        })
    }

    /// Open an isolated in-memory `SQLite` stats store for tests and ephemeral workflows.
    pub fn open_in_memory() -> Result<Self, StatsError> {
        Self::open_in_memory_with_policy(AiuNormalizationPolicy::default())
    }

    /// Open an isolated in-memory `SQLite` stats store with an explicit [`AiuNormalizationPolicy`].
    pub fn open_in_memory_with_policy(
        aiu_policy: AiuNormalizationPolicy,
    ) -> Result<Self, StatsError> {
        aiu_policy.validate()?;
        let mut conn = Connection::open_in_memory().map_err(|err| StatsError::from_sqlite(&err))?;
        configure_pragmas(&conn, false)?;
        initialize_schema(&mut conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(Some(conn))),
            aiu_policy,
            db_path: None,
        })
    }

    /// Return the configured [`AiuNormalizationPolicy`].
    pub const fn aiu_policy(&self) -> AiuNormalizationPolicy {
        self.aiu_policy
    }

    /// Explicitly checkpoint WAL (best-effort) and close the underlying `SQLite` connection so
    /// OS file handles are released immediately before directory cleanup (especially on Windows).
    pub fn close(&self) -> Result<(), StatsError> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| StatsError::internal("stats store mutex poisoned"))?;
        if let Some(conn) = guard.take() {
            if self.db_path.is_some()
                && conn
                    .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
                    .is_err()
            {
                // Best-effort checkpoint; closing the connection still releases handles.
            }
            conn.close()
                .map_err(|(_conn, err)| StatsError::from_sqlite(&err))?;
        }
        Ok(())
    }

    /// Ingest or idempotently update one [`TurnUsageRecord`].
    pub fn record_turn(&self, record: &TurnUsageRecord) -> Result<(), StatsError> {
        record.validate()?;
        let _ = self.record_turns(std::slice::from_ref(record))?;
        Ok(())
    }

    /// Atomically ingest a bounded batch of [`TurnUsageRecord`] entries inside an `IMMEDIATE`
    /// transaction. Re-ingesting the same `(session_id, record_id)` updates the row idempotently
    /// without double-counting.
    pub fn record_turns(&self, records: &[TurnUsageRecord]) -> Result<usize, StatsError> {
        if records.len() > MAX_INGEST_BATCH_LEN {
            return Err(StatsError::LimitExceeded {
                resource: "record_turns_batch",
                observed: u64::try_from(records.len()).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_INGEST_BATCH_LEN).unwrap_or(u64::MAX),
            });
        }
        if records.is_empty() {
            return Ok(0);
        }
        for record in records {
            record.validate()?;
        }

        let count = self.with_conn_mut(|conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| StatsError::from_sqlite(&err))?;
            for record in records {
                upsert_turn_tx(&tx, record, &self.aiu_policy)?;
            }
            tx.commit().map_err(|err| StatsError::from_sqlite(&err))?;
            Ok(records.len())
        })?;
        self.harden_db_files()?;
        Ok(count)
    }

    /// Ingest or idempotently update one [`ToolCallRecord`].
    pub fn record_tool_call(&self, record: &ToolCallRecord) -> Result<(), StatsError> {
        let _ = self.record_tool_calls(std::slice::from_ref(record))?;
        Ok(())
    }

    /// Atomically ingest a bounded batch of [`ToolCallRecord`] entries inside an `IMMEDIATE`
    /// transaction. Re-ingesting the same `(session_id, call_id)` updates idempotently.
    pub fn record_tool_calls(&self, records: &[ToolCallRecord]) -> Result<usize, StatsError> {
        if records.len() > MAX_INGEST_BATCH_LEN {
            return Err(StatsError::LimitExceeded {
                resource: "record_tool_calls_batch",
                observed: u64::try_from(records.len()).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_INGEST_BATCH_LEN).unwrap_or(u64::MAX),
            });
        }
        if records.is_empty() {
            return Ok(0);
        }

        let count = self.with_conn_mut(|conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| StatsError::from_sqlite(&err))?;
            for record in records {
                upsert_tool_call_tx(&tx, record)?;
            }
            tx.commit().map_err(|err| StatsError::from_sqlite(&err))?;
            Ok(records.len())
        })?;
        self.harden_db_files()?;
        Ok(count)
    }

    /// Recompute all dirty hourly turn/tool rollups and session rollups atomically.
    pub fn refresh_rollups(&self) -> Result<RollupRefreshReport, StatsError> {
        let report = self.with_conn_mut(|conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| StatsError::from_sqlite(&err))?;
            let report = refresh_dirty_rollups_tx(&tx)?;
            tx.commit().map_err(|err| StatsError::from_sqlite(&err))?;
            Ok(report)
        })?;
        self.harden_db_files()?;
        Ok(report)
    }

    /// Return the count of hourly buckets awaiting rollup refresh.
    pub fn pending_dirty_hours(&self) -> Result<u64, StatsError> {
        self.with_conn(|conn| {
            let count: i64 = conn
                .query_row("SELECT COUNT(*) FROM rollup_dirty_hours", [], |row| {
                    row.get(0)
                })
                .map_err(|err| StatsError::from_sqlite(&err))?;
            u64::try_from(count).map_err(|_| StatsError::NumericOverflow {
                context: "pending_dirty_hours",
            })
        })
    }

    /// Return overall aggregated turn metrics matching `filter`.
    pub fn query_overall(&self, filter: &StatsFilter) -> Result<UsageRollup, StatsError> {
        self.with_fresh_snapshot(|conn| query_overall_conn(conn, filter))
    }

    /// Return per-`(provider, model)` breakdowns ordered by total USD cost descending.
    pub fn query_by_model(&self, filter: &StatsFilter) -> Result<Vec<ModelBreakdown>, StatsError> {
        self.with_fresh_snapshot(|conn| query_by_model_conn(conn, filter))
    }

    /// Return per-provider breakdowns ordered by total USD cost descending.
    pub fn query_by_provider(
        &self,
        filter: &StatsFilter,
    ) -> Result<Vec<ProviderBreakdown>, StatsError> {
        self.with_fresh_snapshot(|conn| query_by_provider_conn(conn, filter))
    }

    /// Return per-project breakdowns ordered by total USD cost descending.
    pub fn query_by_project(
        &self,
        filter: &StatsFilter,
    ) -> Result<Vec<ProjectBreakdown>, StatsError> {
        self.with_fresh_snapshot(|conn| query_by_project_conn(conn, filter))
    }

    /// Return per-tool call counts, error rates, latencies, and payload bytes ordered by call
    /// count descending.
    pub fn query_by_tool(&self, filter: &StatsFilter) -> Result<Vec<ToolBreakdown>, StatsError> {
        self.with_fresh_snapshot(|conn| query_by_tool_conn(conn, filter))
    }

    /// Return chronological hourly, daily, weekly, or monthly usage time series.
    pub fn query_time_series(
        &self,
        filter: &StatsFilter,
        granularity: TimeGranularity,
    ) -> Result<Vec<TimeSeriesBucket>, StatsError> {
        self.with_fresh_snapshot(|conn| query_time_series_conn(conn, filter, granularity))
    }

    /// Return materialized per-session rollups matching `filter`, ordered by most recent activity
    /// descending, capped at `limit` (bounded by `5_000`).
    pub fn query_sessions(
        &self,
        filter: &StatsFilter,
        limit: usize,
    ) -> Result<Vec<SessionRollup>, StatsError> {
        self.with_fresh_snapshot(|conn| {
            query_sessions_conn(conn, filter, limit.min(MAX_SESSION_LIST_LIMIT))
        })
    }

    /// Look up one session's materialized rollup by [`SessionId`].
    pub fn query_session(
        &self,
        session_id: SessionId,
    ) -> Result<Option<SessionRollup>, StatsError> {
        self.with_fresh_snapshot(|conn| query_session_by_id_conn(conn, session_id))
    }

    /// Build a complete [`DashboardSnapshot`] covering overall metrics, time series, model,
    /// provider, project, tool, and recent session breakdowns.
    pub fn build_dashboard_snapshot(
        &self,
        filter: &StatsFilter,
        granularity: TimeGranularity,
        recent_sessions_limit: usize,
    ) -> Result<DashboardSnapshot, StatsError> {
        self.with_fresh_snapshot(|conn| {
            Ok(DashboardSnapshot {
                overall: query_overall_conn(conn, filter)?,
                granularity,
                time_series: query_time_series_conn(conn, filter, granularity)?,
                by_model: query_by_model_conn(conn, filter)?,
                by_provider: query_by_provider_conn(conn, filter)?,
                by_project: query_by_project_conn(conn, filter)?,
                by_tool: query_by_tool_conn(conn, filter)?,
                recent_sessions: query_sessions_conn(
                    conn,
                    filter,
                    recent_sessions_limit.min(MAX_SESSION_LIST_LIMIT),
                )?,
            })
        })
    }

    /// Perform rollup dirty-check, conditional refresh, and `action` under a single connection
    /// mutex acquisition and transactional `SQLite` snapshot so writers on cloned handles or
    /// concurrent connections cannot interleave between rollup refresh and hybrid raw+rollup scans.
    fn with_fresh_snapshot<T>(
        &self,
        action: impl FnOnce(&Connection) -> Result<T, StatsError>,
    ) -> Result<T, StatsError> {
        let (output, refreshed) = self.with_conn_mut(|conn| {
            {
                let read_tx = conn
                    .transaction_with_behavior(TransactionBehavior::Deferred)
                    .map_err(|err| StatsError::from_sqlite(&err))?;
                if !has_dirty_rollups(&read_tx)? {
                    let result = action(&read_tx)?;
                    read_tx
                        .commit()
                        .map_err(|err| StatsError::from_sqlite(&err))?;
                    return Ok((result, false));
                }
                // Drop `read_tx` before opening an `IMMEDIATE` write transaction so SQLite honors
                // `busy_timeout` instead of rejecting a read-to-write transaction upgrade.
            }

            let write_tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| StatsError::from_sqlite(&err))?;
            let _ = refresh_dirty_rollups_tx(&write_tx)?;
            let result = action(&write_tx)?;
            write_tx
                .commit()
                .map_err(|err| StatsError::from_sqlite(&err))?;
            Ok((result, true))
        })?;
        if refreshed {
            self.harden_db_files()?;
        }
        Ok(output)
    }

    fn with_conn<T>(
        &self,
        action: impl FnOnce(&Connection) -> Result<T, StatsError>,
    ) -> Result<T, StatsError> {
        let guard = self
            .conn
            .lock()
            .map_err(|_| StatsError::internal("stats store mutex poisoned"))?;
        let conn = guard
            .as_ref()
            .ok_or_else(|| StatsError::storage("stats store has been closed"))?;
        action(conn)
    }

    fn with_conn_mut<T>(
        &self,
        action: impl FnOnce(&mut Connection) -> Result<T, StatsError>,
    ) -> Result<T, StatsError> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| StatsError::internal("stats store mutex poisoned"))?;
        let conn = guard
            .as_mut()
            .ok_or_else(|| StatsError::storage("stats store has been closed"))?;
        action(conn)
    }

    fn harden_db_files(&self) -> Result<(), StatsError> {
        if let Some(path) = &self.db_path {
            harden_sqlite_db_files(path)?;
        }
        Ok(())
    }
}

fn has_dirty_rollups(conn: &Connection) -> Result<bool, StatsError> {
    let dirty_hours: i64 = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM rollup_dirty_hours)",
            [],
            |row| row.get(0),
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;
    if dirty_hours != 0 {
        return Ok(true);
    }
    let dirty_sessions: i64 = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM rollup_dirty_sessions)",
            [],
            |row| row.get(0),
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;
    Ok(dirty_sessions != 0)
}

fn upsert_turn_tx(
    tx: &Transaction<'_>,
    record: &TurnUsageRecord,
    aiu_policy: &AiuNormalizationPolicy,
) -> Result<(), StatsError> {
    let total_tokens = record.total_tokens()?;
    let (cost, uncached_input, cost_unpriced, normalized_aiu) =
        record.resolve_billing(aiu_policy)?;

    let (reported_aiu_nano, aiu_missing): (Option<i64>, i64) = match record.aiu {
        AiuReport::NotApplicable => (None, 0),
        AiuReport::Reported { nano_aiu } => (Some(u64_to_i64(nano_aiu, "reported_aiu_nano")?), 0),
        AiuReport::MissingBillingFrame => (None, 1),
    };

    let is_error = i64::from(
        record.finish_reason == ProviderFinishReason::Error || record.error_summary.is_some(),
    );
    let redacted_error = record
        .error_summary
        .as_deref()
        .map(|msg| redact_and_cap(msg, MAX_ERROR_SUMMARY_BYTES));

    let duration_i64 = record
        .duration_ms
        .map(|val| u64_to_i64(val, "duration_ms"))
        .transpose()?;
    let ttft_i64 = record
        .ttft_ms
        .map(|val| u64_to_i64(val, "ttft_ms"))
        .transpose()?;

    tx.execute(
        "INSERT INTO turns (
            session_id, record_id, turn_id, project, provider, model, agent_role,
            timestamp_unix_ms, duration_ms, ttft_ms,
            input_tokens, output_tokens, cached_input_tokens, cache_write_tokens,
            reasoning_tokens, total_tokens,
            cost_input_micro_usd, cost_output_micro_usd, cost_cache_read_micro_usd,
            cost_cache_write_micro_usd, cost_total_micro_usd, cost_uncached_input_micro_usd,
            cost_unpriced,
            reported_aiu_nano, aiu_missing, normalized_aiu_nano,
            finish_reason, is_error, error_summary
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7,
            ?8, ?9, ?10,
            ?11, ?12, ?13, ?14,
            ?15, ?16,
            ?17, ?18, ?19,
            ?20, ?21, ?22,
            ?23,
            ?24, ?25, ?26,
            ?27, ?28, ?29
        )
        ON CONFLICT(session_id, record_id) DO UPDATE SET
            turn_id = excluded.turn_id,
            project = excluded.project,
            provider = excluded.provider,
            model = excluded.model,
            agent_role = excluded.agent_role,
            timestamp_unix_ms = excluded.timestamp_unix_ms,
            duration_ms = excluded.duration_ms,
            ttft_ms = excluded.ttft_ms,
            input_tokens = excluded.input_tokens,
            output_tokens = excluded.output_tokens,
            cached_input_tokens = excluded.cached_input_tokens,
            cache_write_tokens = excluded.cache_write_tokens,
            reasoning_tokens = excluded.reasoning_tokens,
            total_tokens = excluded.total_tokens,
            cost_input_micro_usd = excluded.cost_input_micro_usd,
            cost_output_micro_usd = excluded.cost_output_micro_usd,
            cost_cache_read_micro_usd = excluded.cost_cache_read_micro_usd,
            cost_cache_write_micro_usd = excluded.cost_cache_write_micro_usd,
            cost_total_micro_usd = excluded.cost_total_micro_usd,
            cost_uncached_input_micro_usd = excluded.cost_uncached_input_micro_usd,
            cost_unpriced = excluded.cost_unpriced,
            reported_aiu_nano = excluded.reported_aiu_nano,
            aiu_missing = excluded.aiu_missing,
            normalized_aiu_nano = excluded.normalized_aiu_nano,
            finish_reason = excluded.finish_reason,
            is_error = excluded.is_error,
            error_summary = excluded.error_summary",
        params![
            u64_to_i64(record.session_id.as_u64(), "session_id")?,
            record.record_id.as_str(),
            u64_to_i64(record.turn_id.as_u64(), "turn_id")?,
            record.project.as_str(),
            record.provider.as_str(),
            record.model.as_str(),
            record.agent_role.as_str(),
            u64_to_i64(record.timestamp_unix_ms, "timestamp_unix_ms")?,
            duration_i64,
            ttft_i64,
            u64_to_i64(record.usage.input_tokens, "input_tokens")?,
            u64_to_i64(record.usage.output_tokens, "output_tokens")?,
            u64_to_i64(record.usage.cached_input_tokens, "cached_input_tokens")?,
            u64_to_i64(record.cache_write_tokens, "cache_write_tokens")?,
            u64_to_i64(record.usage.reasoning_tokens, "reasoning_tokens")?,
            u64_to_i64(total_tokens, "total_tokens")?,
            u128_to_i64(cost.input_micro_usd, "cost_input_micro_usd")?,
            u128_to_i64(cost.output_micro_usd, "cost_output_micro_usd")?,
            u128_to_i64(cost.cache_read_micro_usd, "cost_cache_read_micro_usd")?,
            u128_to_i64(cost.cache_write_micro_usd, "cost_cache_write_micro_usd")?,
            u128_to_i64(cost.total_micro_usd, "cost_total_micro_usd")?,
            u128_to_i64(uncached_input, "cost_uncached_input_micro_usd")?,
            i64::from(cost_unpriced),
            reported_aiu_nano,
            aiu_missing,
            u128_to_i64(normalized_aiu, "normalized_aiu_nano")?,
            finish_reason_as_str(record.finish_reason),
            is_error,
            redacted_error,
        ],
    )
    .map_err(|err| StatsError::from_sqlite(&err))?;

    Ok(())
}

fn upsert_tool_call_tx(tx: &Transaction<'_>, record: &ToolCallRecord) -> Result<(), StatsError> {
    let redacted_error = record
        .error_code
        .as_deref()
        .map(|code| redact_and_cap(code, MAX_ERROR_SUMMARY_BYTES));

    tx.execute(
        "INSERT INTO tool_calls (
            session_id, call_id, turn_id, record_id, project, provider, model, tool_name,
            timestamp_unix_ms, duration_ms, args_bytes, result_bytes, succeeded, error_code
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
            ?9, ?10, ?11, ?12, ?13, ?14
        )
        ON CONFLICT(session_id, call_id) DO UPDATE SET
            turn_id = excluded.turn_id,
            record_id = excluded.record_id,
            project = excluded.project,
            provider = excluded.provider,
            model = excluded.model,
            tool_name = excluded.tool_name,
            timestamp_unix_ms = excluded.timestamp_unix_ms,
            duration_ms = excluded.duration_ms,
            args_bytes = excluded.args_bytes,
            result_bytes = excluded.result_bytes,
            succeeded = excluded.succeeded,
            error_code = excluded.error_code",
        params![
            u64_to_i64(record.session_id.as_u64(), "session_id")?,
            u64_to_i64(record.call_id.as_u64(), "call_id")?,
            u64_to_i64(record.turn_id.as_u64(), "turn_id")?,
            record.record_id.as_str(),
            record.project.as_str(),
            record.provider.as_str(),
            record.model.as_str(),
            record.tool_name.as_str(),
            u64_to_i64(record.timestamp_unix_ms, "timestamp_unix_ms")?,
            u64_to_i64(record.duration_ms, "duration_ms")?,
            u64_to_i64(record.args_bytes, "args_bytes")?,
            u64_to_i64(record.result_bytes, "result_bytes")?,
            i64::from(record.succeeded),
            redacted_error,
        ],
    )
    .map_err(|err| StatsError::from_sqlite(&err))?;

    Ok(())
}

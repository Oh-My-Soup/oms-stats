//! Transactional materialization of dirty hourly turn/tool rollups and per-session rollups.

use rusqlite::{OptionalExtension, Transaction, params};

use crate::{
    error::StatsError,
    store::{calendar::HOUR_MS, types::RollupRefreshReport},
};

/// Refresh all dirty hourly buckets and session rollups inside an active `IMMEDIATE` transaction.
pub(crate) fn refresh_dirty_rollups_tx(
    tx: &Transaction<'_>,
) -> Result<RollupRefreshReport, StatsError> {
    let dirty_hours: Vec<i64> = {
        let mut stmt = tx
            .prepare("SELECT bucket_ms FROM rollup_dirty_hours ORDER BY bucket_ms DESC")
            .map_err(|err| StatsError::from_sqlite(&err))?;
        let rows = stmt
            .query_map([], |row| row.get(0))
            .map_err(|err| StatsError::from_sqlite(&err))?;
        let mut collected = Vec::new();
        for item in rows {
            collected.push(item.map_err(|err| StatsError::from_sqlite(&err))?);
        }
        collected
    };

    let hour_span_inclusive = i64::try_from(HOUR_MS.saturating_sub(1)).unwrap_or(3_599_999);

    for &bucket_ms in &dirty_hours {
        let bucket_end_inclusive = bucket_ms
            .checked_add(hour_span_inclusive)
            .unwrap_or(i64::MAX);

        tx.execute(
            "DELETE FROM hourly_turn_rollups WHERE bucket_ms = ?1",
            params![bucket_ms],
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;

        tx.execute(
            "INSERT INTO hourly_turn_rollups (
                bucket_ms, project, provider, model, agent_role,
                turn_count, error_count,
                input_tokens, output_tokens, cached_input_tokens, cache_write_tokens,
                reasoning_tokens, total_tokens,
                cost_input_micro_usd, cost_output_micro_usd, cost_cache_read_micro_usd,
                cost_cache_write_micro_usd, cost_total_micro_usd, cost_uncached_input_micro_usd,
                unpriced_turns,
                reported_aiu_nano, reported_aiu_turns, aiu_missing_turns, normalized_aiu_nano,
                duration_sum_ms, duration_count, ttft_sum_ms, ttft_count,
                tps_output_tokens, tps_duration_ms,
                first_ts_ms, last_ts_ms
            )
            SELECT
                ?1 AS bucket_ms,
                project,
                provider,
                model,
                agent_role,
                COUNT(*) AS turn_count,
                SUM(is_error) AS error_count,
                SUM(input_tokens) AS input_tokens,
                SUM(output_tokens) AS output_tokens,
                SUM(cached_input_tokens) AS cached_input_tokens,
                SUM(cache_write_tokens) AS cache_write_tokens,
                SUM(reasoning_tokens) AS reasoning_tokens,
                SUM(total_tokens) AS total_tokens,
                SUM(cost_input_micro_usd) AS cost_input_micro_usd,
                SUM(cost_output_micro_usd) AS cost_output_micro_usd,
                SUM(cost_cache_read_micro_usd) AS cost_cache_read_micro_usd,
                SUM(cost_cache_write_micro_usd) AS cost_cache_write_micro_usd,
                SUM(cost_total_micro_usd) AS cost_total_micro_usd,
                SUM(cost_uncached_input_micro_usd) AS cost_uncached_input_micro_usd,
                SUM(cost_unpriced) AS unpriced_turns,
                COALESCE(SUM(reported_aiu_nano), 0) AS reported_aiu_nano,
                COUNT(reported_aiu_nano) AS reported_aiu_turns,
                SUM(aiu_missing) AS aiu_missing_turns,
                SUM(normalized_aiu_nano) AS normalized_aiu_nano,
                COALESCE(SUM(duration_ms), 0) AS duration_sum_ms,
                COUNT(duration_ms) AS duration_count,
                COALESCE(SUM(ttft_ms), 0) AS ttft_sum_ms,
                COUNT(ttft_ms) AS ttft_count,
                COALESCE(SUM(CASE WHEN duration_ms > 0 THEN output_tokens ELSE 0 END), 0) AS tps_output_tokens,
                COALESCE(SUM(CASE WHEN duration_ms > 0 THEN duration_ms ELSE 0 END), 0) AS tps_duration_ms,
                MIN(timestamp_unix_ms) AS first_ts_ms,
                MAX(timestamp_unix_ms) AS last_ts_ms
            FROM turns
            WHERE timestamp_unix_ms >= ?1 AND timestamp_unix_ms <= ?2
            GROUP BY project, provider, model, agent_role",
            params![bucket_ms, bucket_end_inclusive],
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;

        tx.execute(
            "DELETE FROM hourly_tool_rollups WHERE bucket_ms = ?1",
            params![bucket_ms],
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;

        tx.execute(
            "INSERT INTO hourly_tool_rollups (
                bucket_ms, project, provider, model, tool_name,
                call_count, error_count, duration_sum_ms, duration_max_ms,
                args_bytes, result_bytes, last_used_ms
            )
            SELECT
                ?1 AS bucket_ms,
                project,
                provider,
                model,
                tool_name,
                COUNT(*) AS call_count,
                SUM(CASE WHEN succeeded = 0 THEN 1 ELSE 0 END) AS error_count,
                SUM(duration_ms) AS duration_sum_ms,
                MAX(duration_ms) AS duration_max_ms,
                SUM(args_bytes) AS args_bytes,
                SUM(result_bytes) AS result_bytes,
                MAX(timestamp_unix_ms) AS last_used_ms
            FROM tool_calls
            WHERE timestamp_unix_ms >= ?1 AND timestamp_unix_ms <= ?2
            GROUP BY project, provider, model, tool_name",
            params![bucket_ms, bucket_end_inclusive],
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;

        tx.execute(
            "DELETE FROM rollup_dirty_hours WHERE bucket_ms = ?1",
            params![bucket_ms],
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;
    }

    let dirty_sessions: Vec<i64> = {
        let mut stmt = tx
            .prepare("SELECT session_id FROM rollup_dirty_sessions ORDER BY session_id ASC")
            .map_err(|err| StatsError::from_sqlite(&err))?;
        let rows = stmt
            .query_map([], |row| row.get(0))
            .map_err(|err| StatsError::from_sqlite(&err))?;
        let mut collected = Vec::new();
        for item in rows {
            collected.push(item.map_err(|err| StatsError::from_sqlite(&err))?);
        }
        collected
    };

    for &session_id in &dirty_sessions {
        rebuild_session_rollup_tx(tx, session_id)?;
        tx.execute(
            "DELETE FROM rollup_dirty_sessions WHERE session_id = ?1",
            params![session_id],
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;
    }

    Ok(RollupRefreshReport {
        refreshed_hours: dirty_hours.len(),
        refreshed_sessions: dirty_sessions.len(),
    })
}

fn rebuild_session_rollup_tx(tx: &Transaction<'_>, session_id: i64) -> Result<(), StatsError> {
    tx.execute(
        "DELETE FROM session_rollups WHERE session_id = ?1",
        params![session_id],
    )
    .map_err(|err| StatsError::from_sqlite(&err))?;

    let turn_stats: Option<SessionTurnAgg> = tx
        .query_row(
            "SELECT
                project,
                MIN(timestamp_unix_ms),
                MAX(timestamp_unix_ms),
                COUNT(*),
                SUM(is_error),
                SUM(input_tokens),
                SUM(output_tokens),
                SUM(cached_input_tokens),
                SUM(cache_write_tokens),
                SUM(reasoning_tokens),
                SUM(total_tokens),
                SUM(cost_total_micro_usd),
                SUM(cost_unpriced),
                COALESCE(SUM(reported_aiu_nano), 0),
                COUNT(reported_aiu_nano),
                SUM(aiu_missing),
                SUM(normalized_aiu_nano),
                COALESCE(SUM(duration_ms), 0)
            FROM turns
            WHERE session_id = ?1
            GROUP BY session_id",
            params![session_id],
            |row| {
                Ok(SessionTurnAgg {
                    project: row.get(0)?,
                    first_ts: row.get(1)?,
                    last_ts: row.get(2)?,
                    turn_count: row.get(3)?,
                    error_count: row.get(4)?,
                    input_tokens: row.get(5)?,
                    output_tokens: row.get(6)?,
                    cached_input_tokens: row.get(7)?,
                    cache_write_tokens: row.get(8)?,
                    reasoning_tokens: row.get(9)?,
                    total_tokens: row.get(10)?,
                    cost_total: row.get(11)?,
                    unpriced_turns: row.get(12)?,
                    reported_aiu: row.get(13)?,
                    reported_turns: row.get(14)?,
                    missing_turns: row.get(15)?,
                    normalized_aiu: row.get(16)?,
                    duration_sum: row.get(17)?,
                })
            },
        )
        .optional()
        .map_err(|err| StatsError::from_sqlite(&err))?;

    let tool_stats: Option<SessionToolAgg> = tx
        .query_row(
            "SELECT
                project,
                MIN(timestamp_unix_ms),
                MAX(timestamp_unix_ms),
                COUNT(*),
                SUM(CASE WHEN succeeded = 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(duration_ms), 0)
            FROM tool_calls
            WHERE session_id = ?1
            GROUP BY session_id",
            params![session_id],
            |row| {
                Ok(SessionToolAgg {
                    project: row.get(0)?,
                    first_ts: row.get(1)?,
                    last_ts: row.get(2)?,
                    call_count: row.get(3)?,
                    error_count: row.get(4)?,
                    duration_sum: row.get(5)?,
                })
            },
        )
        .optional()
        .map_err(|err| StatsError::from_sqlite(&err))?;

    let (project, first_ts, last_ts, turn_part, tool_part) = match (turn_stats, tool_stats) {
        (None, None) => return Ok(()),
        (Some(turns), Some(tools)) => (
            turns.project.clone(),
            turns.first_ts.min(tools.first_ts),
            turns.last_ts.max(tools.last_ts),
            Some(turns),
            Some(tools),
        ),
        (Some(turns), None) => (
            turns.project.clone(),
            turns.first_ts,
            turns.last_ts,
            Some(turns),
            None,
        ),
        (None, Some(tools)) => (
            tools.project.clone(),
            tools.first_ts,
            tools.last_ts,
            None,
            Some(tools),
        ),
    };

    let (
        turn_count,
        error_count,
        input_tokens,
        output_tokens,
        cached_input_tokens,
        cache_write_tokens,
        reasoning_tokens,
        total_tokens,
        cost_total,
        unpriced_turns,
        reported_aiu,
        reported_turns,
        missing_turns,
        normalized_aiu,
        duration_sum,
    ) = match turn_part {
        Some(turns) => (
            turns.turn_count,
            turns.error_count,
            turns.input_tokens,
            turns.output_tokens,
            turns.cached_input_tokens,
            turns.cache_write_tokens,
            turns.reasoning_tokens,
            turns.total_tokens,
            turns.cost_total,
            turns.unpriced_turns,
            turns.reported_aiu,
            turns.reported_turns,
            turns.missing_turns,
            turns.normalized_aiu,
            turns.duration_sum,
        ),
        None => (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    };

    let (tool_call_count, tool_error_count, tool_duration_sum) = match tool_part {
        Some(tools) => (tools.call_count, tools.error_count, tools.duration_sum),
        None => (0, 0, 0),
    };

    tx.execute(
        "INSERT INTO session_rollups (
            session_id, project, first_ts_ms, last_ts_ms,
            turn_count, error_count, tool_call_count, tool_error_count,
            input_tokens, output_tokens, cached_input_tokens, cache_write_tokens,
            reasoning_tokens, total_tokens, cost_total_micro_usd, unpriced_turns,
            reported_aiu_nano, reported_aiu_turns, aiu_missing_turns, normalized_aiu_nano,
            duration_sum_ms, tool_duration_sum_ms
        ) VALUES (
            ?1, ?2, ?3, ?4,
            ?5, ?6, ?7, ?8,
            ?9, ?10, ?11, ?12,
            ?13, ?14, ?15, ?16,
            ?17, ?18, ?19, ?20,
            ?21, ?22
        )",
        params![
            session_id,
            project,
            first_ts,
            last_ts,
            turn_count,
            error_count,
            tool_call_count,
            tool_error_count,
            input_tokens,
            output_tokens,
            cached_input_tokens,
            cache_write_tokens,
            reasoning_tokens,
            total_tokens,
            cost_total,
            unpriced_turns,
            reported_aiu,
            reported_turns,
            missing_turns,
            normalized_aiu,
            duration_sum,
            tool_duration_sum,
        ],
    )
    .map_err(|err| StatsError::from_sqlite(&err))?;

    Ok(())
}

struct SessionTurnAgg {
    project: String,
    first_ts: i64,
    last_ts: i64,
    turn_count: i64,
    error_count: i64,
    input_tokens: i64,
    output_tokens: i64,
    cached_input_tokens: i64,
    cache_write_tokens: i64,
    reasoning_tokens: i64,
    total_tokens: i64,
    cost_total: i64,
    unpriced_turns: i64,
    reported_aiu: i64,
    reported_turns: i64,
    missing_turns: i64,
    normalized_aiu: i64,
    duration_sum: i64,
}

struct SessionToolAgg {
    project: String,
    first_ts: i64,
    last_ts: i64,
    call_count: i64,
    error_count: i64,
    duration_sum: i64,
}

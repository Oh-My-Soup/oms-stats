//! Tool-call breakdown queries, materialized session rollup queries, and compact terminal
//! summary formatting for `oms stats --summary`.

use std::collections::BTreeMap;

use oms_contracts::SessionId;
use oms_sdk::sanitize_terminal_text;
use rusqlite::{Connection, Row, params, types::Value};

use crate::{
    aiu::{AiuSummary, format_micro_usd, format_nano_aiu},
    error::StatsError,
    ids::{ProjectKey, ToolName},
    redact::redact_secrets,
    store::{
        plan::{MAX_BREAKDOWN_GROUPS, MAX_SESSION_LIST_LIMIT, QueryPlan, ratio_bps},
        schema::{i64_to_u64, i64_to_u128, u64_to_i64},
        types::{DashboardSnapshot, SessionRollup, StatsFilter, TimeRange, ToolBreakdown},
    },
};

#[derive(Debug, Clone, Default)]
struct ToolAccumulator {
    call_count: u64,
    error_count: u64,
    duration_sum_ms: u128,
    duration_max_ms: u64,
    args_bytes: u128,
    result_bytes: u128,
    last_used_ms: u64,
}

impl ToolAccumulator {
    fn merge_row(&mut self, row: &ToolRowSlice) -> Result<(), StatsError> {
        self.call_count =
            self.call_count
                .checked_add(row.call_count)
                .ok_or(StatsError::NumericOverflow {
                    context: "tool call_count",
                })?;
        self.error_count =
            self.error_count
                .checked_add(row.error_count)
                .ok_or(StatsError::NumericOverflow {
                    context: "tool error_count",
                })?;
        self.duration_sum_ms = self
            .duration_sum_ms
            .checked_add(row.duration_sum_ms)
            .ok_or(StatsError::NumericOverflow {
                context: "tool duration_sum_ms",
            })?;
        self.duration_max_ms = self.duration_max_ms.max(row.duration_max_ms);
        self.args_bytes =
            self.args_bytes
                .checked_add(row.args_bytes)
                .ok_or(StatsError::NumericOverflow {
                    context: "tool args_bytes",
                })?;
        self.result_bytes =
            self.result_bytes
                .checked_add(row.result_bytes)
                .ok_or(StatsError::NumericOverflow {
                    context: "tool result_bytes",
                })?;
        self.last_used_ms = self.last_used_ms.max(row.last_used_ms);
        Ok(())
    }

    fn finish(self, tool_name: ToolName) -> ToolBreakdown {
        let error_rate_bps = ratio_bps(u128::from(self.error_count), u128::from(self.call_count));
        let avg_duration_ms = if self.call_count > 0 {
            let mean = self.duration_sum_ms / u128::from(self.call_count);
            u64::try_from(mean).unwrap_or(u64::MAX)
        } else {
            0
        };
        ToolBreakdown {
            tool_name,
            call_count: self.call_count,
            error_count: self.error_count,
            error_rate_bps,
            total_duration_ms: self.duration_sum_ms,
            avg_duration_ms,
            max_duration_ms: self.duration_max_ms,
            total_args_bytes: self.args_bytes,
            total_result_bytes: self.result_bytes,
            last_used_unix_ms: self.last_used_ms,
        }
    }
}

struct ToolRowSlice {
    tool_name: String,
    call_count: u64,
    error_count: u64,
    duration_sum_ms: u128,
    duration_max_ms: u64,
    args_bytes: u128,
    result_bytes: u128,
    last_used_ms: u64,
}

pub(crate) fn query_by_tool_conn(
    conn: &Connection,
    filter: &StatsFilter,
) -> Result<Vec<ToolBreakdown>, StatsError> {
    let plan = QueryPlan::for_tool_filter(filter)?;
    let mut groups: BTreeMap<String, ToolAccumulator> = BTreeMap::new();
    let mut merge = |slice: ToolRowSlice| -> Result<(), StatsError> {
        if !groups.contains_key(&slice.tool_name) && groups.len() >= MAX_BREAKDOWN_GROUPS {
            return Err(StatsError::LimitExceeded {
                resource: "tool_breakdown_groups",
                observed: u64::try_from(groups.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_BREAKDOWN_GROUPS).unwrap_or(u64::MAX),
            });
        }
        groups
            .entry(slice.tool_name.clone())
            .or_default()
            .merge_row(&slice)
    };

    match plan {
        QueryPlan::RollupsOnly {
            bucket_min,
            bucket_max_excl,
        } => scan_tool_rollups(conn, filter, bucket_min, bucket_max_excl, &mut merge)?,
        QueryPlan::RawOnly {
            start_incl,
            end_incl,
        } => scan_raw_tools(conn, filter, start_incl, end_incl, &mut merge)?,
        QueryPlan::Hybrid {
            rollup_min,
            rollup_max_excl,
            left_raw,
            right_raw,
        } => {
            if let Some((left_start, left_end)) = left_raw {
                scan_raw_tools(conn, filter, Some(left_start), Some(left_end), &mut merge)?;
            }
            scan_tool_rollups(conn, filter, Some(rollup_min), rollup_max_excl, &mut merge)?;
            if let Some((right_start, right_end)) = right_raw {
                scan_raw_tools(conn, filter, Some(right_start), Some(right_end), &mut merge)?;
            }
        }
    }

    let mut out = Vec::with_capacity(groups.len());
    for (name_raw, acc) in groups {
        out.push(acc.finish(ToolName::new(&name_raw)?));
    }
    out.sort_by(|left, right| {
        right
            .call_count
            .cmp(&left.call_count)
            .then_with(|| right.total_duration_ms.cmp(&left.total_duration_ms))
            .then_with(|| left.tool_name.cmp(&right.tool_name))
    });
    Ok(out)
}

fn scan_tool_rollups<F>(
    conn: &Connection,
    filter: &StatsFilter,
    bucket_min: Option<u64>,
    bucket_max_excl: Option<u64>,
    visitor: &mut F,
) -> Result<(), StatsError>
where
    F: FnMut(ToolRowSlice) -> Result<(), StatsError>,
{
    let mut sql = String::from(
        "SELECT
            tool_name, call_count, error_count, duration_sum_ms, duration_max_ms,
            args_bytes, result_bytes, last_used_ms
        FROM hourly_tool_rollups
        WHERE 1 = 1",
    );
    let mut bind_vals: Vec<Value> = Vec::new();
    if let Some(min_ms) = bucket_min {
        sql.push_str(" AND bucket_ms >= ?");
        bind_vals.push(Value::Integer(u64_to_i64(min_ms, "bucket_min")?));
    }
    if let Some(max_ms) = bucket_max_excl {
        sql.push_str(" AND bucket_ms < ?");
        bind_vals.push(Value::Integer(u64_to_i64(max_ms, "bucket_max_excl")?));
    }
    append_tool_filters(&mut sql, &mut bind_vals, filter, false)?;

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| StatsError::from_sqlite(&err))?;
    let mut rows = stmt
        .query(rusqlite::params_from_iter(bind_vals))
        .map_err(|err| StatsError::from_sqlite(&err))?;

    while let Some(row) = rows.next().map_err(|err| StatsError::from_sqlite(&err))? {
        let get_i64 = |col: usize| -> Result<i64, StatsError> {
            row.get(col).map_err(|err| StatsError::from_sqlite(&err))
        };
        let tool_name: String = row.get(0).map_err(|err| StatsError::from_sqlite(&err))?;
        visitor(ToolRowSlice {
            tool_name,
            call_count: i64_to_u64(get_i64(1)?, "call_count")?,
            error_count: i64_to_u64(get_i64(2)?, "error_count")?,
            duration_sum_ms: i64_to_u128(get_i64(3)?, "duration_sum_ms")?,
            duration_max_ms: i64_to_u64(get_i64(4)?, "duration_max_ms")?,
            args_bytes: i64_to_u128(get_i64(5)?, "args_bytes")?,
            result_bytes: i64_to_u128(get_i64(6)?, "result_bytes")?,
            last_used_ms: i64_to_u64(get_i64(7)?, "last_used_ms")?,
        })?;
    }
    Ok(())
}

fn scan_raw_tools<F>(
    conn: &Connection,
    filter: &StatsFilter,
    start_incl: Option<u64>,
    end_incl: Option<u64>,
    visitor: &mut F,
) -> Result<(), StatsError>
where
    F: FnMut(ToolRowSlice) -> Result<(), StatsError>,
{
    let mut sql = String::from(
        "SELECT
            tool_name, succeeded, duration_ms, args_bytes, result_bytes, timestamp_unix_ms
        FROM tool_calls
        WHERE 1 = 1",
    );
    let mut bind_vals: Vec<Value> = Vec::new();
    if let Some(start_ms) = start_incl {
        sql.push_str(" AND timestamp_unix_ms >= ?");
        bind_vals.push(Value::Integer(u64_to_i64(start_ms, "start_incl")?));
    }
    if let Some(end_ms) = end_incl {
        sql.push_str(" AND timestamp_unix_ms <= ?");
        bind_vals.push(Value::Integer(u64_to_i64(end_ms, "end_incl")?));
    }
    append_tool_filters(&mut sql, &mut bind_vals, filter, true)?;

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| StatsError::from_sqlite(&err))?;
    let mut rows = stmt
        .query(rusqlite::params_from_iter(bind_vals))
        .map_err(|err| StatsError::from_sqlite(&err))?;

    while let Some(row) = rows.next().map_err(|err| StatsError::from_sqlite(&err))? {
        let get_i64 = |col: usize| -> Result<i64, StatsError> {
            row.get(col).map_err(|err| StatsError::from_sqlite(&err))
        };
        let tool_name: String = row.get(0).map_err(|err| StatsError::from_sqlite(&err))?;
        let succeeded = get_i64(1)? != 0;
        let duration_ms = i64_to_u64(get_i64(2)?, "duration_ms")?;
        visitor(ToolRowSlice {
            tool_name,
            call_count: 1,
            error_count: u64::from(!succeeded),
            duration_sum_ms: u128::from(duration_ms),
            duration_max_ms: duration_ms,
            args_bytes: i64_to_u128(get_i64(3)?, "args_bytes")?,
            result_bytes: i64_to_u128(get_i64(4)?, "result_bytes")?,
            last_used_ms: i64_to_u64(get_i64(5)?, "timestamp_unix_ms")?,
        })?;
    }
    Ok(())
}

fn append_tool_filters(
    sql: &mut String,
    bind_vals: &mut Vec<Value>,
    filter: &StatsFilter,
    is_raw: bool,
) -> Result<(), StatsError> {
    if let Some(project) = &filter.project {
        sql.push_str(" AND project = ?");
        bind_vals.push(Value::Text(project.as_str().to_owned()));
    }
    if let Some(provider) = &filter.provider {
        sql.push_str(" AND provider = ?");
        bind_vals.push(Value::Text(provider.as_str().to_owned()));
    }
    if let Some(model) = &filter.model {
        sql.push_str(" AND model = ?");
        bind_vals.push(Value::Text(model.as_str().to_owned()));
    }
    if is_raw {
        if let Some(session_id) = filter.session_id {
            sql.push_str(" AND session_id = ?");
            bind_vals.push(Value::Integer(u64_to_i64(
                session_id.as_u64(),
                "session_id",
            )?));
        }
        if let Some(role) = filter.agent_role {
            sql.push_str(
                " AND EXISTS (SELECT 1 FROM turns t \
                 WHERE t.session_id = tool_calls.session_id \
                 AND t.record_id = tool_calls.record_id \
                 AND t.agent_role = ?)",
            );
            bind_vals.push(Value::Text(role.as_str().to_owned()));
        }
    }
    Ok(())
}

pub(crate) fn query_sessions_conn(
    conn: &Connection,
    filter: &StatsFilter,
    limit: usize,
) -> Result<Vec<SessionRollup>, StatsError> {
    filter.time_range.validate()?;
    let capped_limit = limit.min(MAX_SESSION_LIST_LIMIT);
    if capped_limit == 0 {
        return Ok(Vec::new());
    }

    let mut sql = String::from(
        "SELECT
            session_id, project, first_ts_ms, last_ts_ms,
            turn_count, error_count, tool_call_count, tool_error_count,
            input_tokens, output_tokens, cached_input_tokens, cache_write_tokens,
            reasoning_tokens, total_tokens, cost_total_micro_usd, unpriced_turns,
            reported_aiu_nano, reported_aiu_turns, aiu_missing_turns, normalized_aiu_nano,
            duration_sum_ms, tool_duration_sum_ms
        FROM session_rollups
        WHERE 1 = 1",
    );
    let mut bind_vals: Vec<Value> = Vec::new();
    match filter.time_range {
        TimeRange::All => {}
        TimeRange::Since { start_unix_ms } => {
            sql.push_str(" AND last_ts_ms >= ?");
            bind_vals.push(Value::Integer(u64_to_i64(start_unix_ms, "start_unix_ms")?));
        }
        TimeRange::Between {
            start_unix_ms,
            end_unix_ms,
        } => {
            sql.push_str(" AND last_ts_ms >= ? AND first_ts_ms <= ?");
            bind_vals.push(Value::Integer(u64_to_i64(start_unix_ms, "start_unix_ms")?));
            bind_vals.push(Value::Integer(u64_to_i64(end_unix_ms, "end_unix_ms")?));
        }
    }
    if let Some(project) = &filter.project {
        sql.push_str(" AND project = ?");
        bind_vals.push(Value::Text(project.as_str().to_owned()));
    }
    if let Some(session_id) = filter.session_id {
        sql.push_str(" AND session_id = ?");
        bind_vals.push(Value::Integer(u64_to_i64(
            session_id.as_u64(),
            "session_id",
        )?));
    }
    if filter.provider.is_some() || filter.model.is_some() || filter.agent_role.is_some() {
        sql.push_str(
            " AND EXISTS (SELECT 1 FROM turns t WHERE t.session_id = session_rollups.session_id",
        );
        match filter.time_range {
            TimeRange::All => {}
            TimeRange::Since { start_unix_ms } => {
                sql.push_str(" AND t.timestamp_unix_ms >= ?");
                bind_vals.push(Value::Integer(u64_to_i64(start_unix_ms, "start_unix_ms")?));
            }
            TimeRange::Between {
                start_unix_ms,
                end_unix_ms,
            } => {
                sql.push_str(" AND t.timestamp_unix_ms >= ? AND t.timestamp_unix_ms <= ?");
                bind_vals.push(Value::Integer(u64_to_i64(start_unix_ms, "start_unix_ms")?));
                bind_vals.push(Value::Integer(u64_to_i64(end_unix_ms, "end_unix_ms")?));
            }
        }
        if let Some(provider) = &filter.provider {
            sql.push_str(" AND t.provider = ?");
            bind_vals.push(Value::Text(provider.as_str().to_owned()));
        }
        if let Some(model) = &filter.model {
            sql.push_str(" AND t.model = ?");
            bind_vals.push(Value::Text(model.as_str().to_owned()));
        }
        if let Some(role) = filter.agent_role {
            sql.push_str(" AND t.agent_role = ?");
            bind_vals.push(Value::Text(role.as_str().to_owned()));
        }
        sql.push(')');
    }
    sql.push_str(" ORDER BY last_ts_ms DESC, session_id DESC LIMIT ?");
    bind_vals.push(Value::Integer(u64_to_i64(
        u64::try_from(capped_limit).unwrap_or(u64::MAX),
        "limit",
    )?));

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| StatsError::from_sqlite(&err))?;
    let mut rows = stmt
        .query(rusqlite::params_from_iter(bind_vals))
        .map_err(|err| StatsError::from_sqlite(&err))?;

    let mut out = Vec::new();
    while let Some(row) = rows.next().map_err(|err| StatsError::from_sqlite(&err))? {
        out.push(decode_session_rollup_row(row)?);
    }
    Ok(out)
}

pub(crate) fn query_session_by_id_conn(
    conn: &Connection,
    session_id: SessionId,
) -> Result<Option<SessionRollup>, StatsError> {
    let sid_i64 = u64_to_i64(session_id.as_u64(), "session_id")?;
    let mut stmt = conn
        .prepare(
            "SELECT
                session_id, project, first_ts_ms, last_ts_ms,
                turn_count, error_count, tool_call_count, tool_error_count,
                input_tokens, output_tokens, cached_input_tokens, cache_write_tokens,
                reasoning_tokens, total_tokens, cost_total_micro_usd, unpriced_turns,
                reported_aiu_nano, reported_aiu_turns, aiu_missing_turns, normalized_aiu_nano,
                duration_sum_ms, tool_duration_sum_ms
            FROM session_rollups
            WHERE session_id = ?1",
        )
        .map_err(|err| StatsError::from_sqlite(&err))?;

    let mut rows = stmt
        .query(params![sid_i64])
        .map_err(|err| StatsError::from_sqlite(&err))?;
    if let Some(row) = rows.next().map_err(|err| StatsError::from_sqlite(&err))? {
        Ok(Some(decode_session_rollup_row(row)?))
    } else {
        Ok(None)
    }
}

fn decode_session_rollup_row(row: &Row<'_>) -> Result<SessionRollup, StatsError> {
    let get_i64 = |col: usize| -> Result<i64, StatsError> {
        row.get(col).map_err(|err| StatsError::from_sqlite(&err))
    };
    let project_raw: String = row.get(1).map_err(|err| StatsError::from_sqlite(&err))?;
    Ok(SessionRollup {
        session_id: SessionId::new(i64_to_u64(get_i64(0)?, "session_id")?),
        project: ProjectKey::new(&project_raw)?,
        first_timestamp_unix_ms: i64_to_u64(get_i64(2)?, "first_ts_ms")?,
        last_timestamp_unix_ms: i64_to_u64(get_i64(3)?, "last_ts_ms")?,
        turn_count: i64_to_u64(get_i64(4)?, "turn_count")?,
        error_count: i64_to_u64(get_i64(5)?, "error_count")?,
        tool_call_count: i64_to_u64(get_i64(6)?, "tool_call_count")?,
        tool_error_count: i64_to_u64(get_i64(7)?, "tool_error_count")?,
        input_tokens: i64_to_u128(get_i64(8)?, "input_tokens")?,
        output_tokens: i64_to_u128(get_i64(9)?, "output_tokens")?,
        cached_input_tokens: i64_to_u128(get_i64(10)?, "cached_input_tokens")?,
        cache_write_tokens: i64_to_u128(get_i64(11)?, "cache_write_tokens")?,
        reasoning_tokens: i64_to_u128(get_i64(12)?, "reasoning_tokens")?,
        total_tokens: i64_to_u128(get_i64(13)?, "total_tokens")?,
        total_cost_micro_usd: i64_to_u128(get_i64(14)?, "cost_total_micro_usd")?,
        unpriced_turns: i64_to_u64(get_i64(15)?, "unpriced_turns")?,
        aiu: AiuSummary {
            reported_nano_aiu: i64_to_u128(get_i64(16)?, "reported_aiu_nano")?,
            reported_turns: i64_to_u64(get_i64(17)?, "reported_aiu_turns")?,
            missing_billing_frame_turns: i64_to_u64(get_i64(18)?, "aiu_missing_turns")?,
            normalized_nano_aiu: i64_to_u128(get_i64(19)?, "normalized_aiu_nano")?,
        },
        total_turn_duration_ms: i64_to_u128(get_i64(20)?, "duration_sum_ms")?,
        total_tool_duration_ms: i64_to_u128(get_i64(21)?, "tool_duration_sum_ms")?,
    })
}

/// Format a compact terminal summary for `oms stats --summary` with sanitized user-supplied labels.
pub fn format_stats_summary_text(snapshot: &DashboardSnapshot) -> String {
    let overall = &snapshot.overall;
    let mut lines = Vec::new();
    lines.push("OMS Usage Summary".to_owned());
    lines.push("=================".to_owned());
    lines.push(format!(
        "Turns:       {} ({} ok, {} failed, {:.2}% error rate)",
        overall.turn_count,
        overall.successful_turns,
        overall.failed_turns,
        overall.error_rate_percent(),
    ));
    lines.push(format!(
        "Tokens:      {} total (in: {}, cached: {}, cache_write: {}, out: {}, reasoning: {})",
        overall.total_tokens,
        overall.input_tokens,
        overall.cached_input_tokens,
        overall.cache_write_tokens,
        overall.output_tokens,
        overall.reasoning_tokens,
    ));
    lines.push(format!(
        "Cache:       {:.2}% hit rate, {:.2}% prompt cost savings",
        overall.cache_hit_rate_percent(),
        overall.cache_savings_percent(),
    ));
    lines.push(format!(
        "Cost (USD):  {} ({} unpriced turns)",
        format_micro_usd(overall.cost.total_micro_usd, 6),
        overall.unpriced_turns,
    ));
    lines.push(format!(
        "AIU:         {} normalized | {} reported",
        format_nano_aiu(overall.aiu.normalized_nano_aiu, 4),
        overall.aiu.format_reported(4),
    ));
    if let Some(avg_ms) = overall.avg_duration_ms {
        let ttft_str = overall
            .avg_ttft_ms
            .map_or_else(|| "-".to_owned(), |ttft| format!("{ttft}ms"));
        lines.push(format!("Latency:     avg {avg_ms}ms | avg TTFT {ttft_str}"));
    }

    if !snapshot.by_model.is_empty() {
        lines.push(String::new());
        lines.push("Top Models:".to_owned());
        for row in snapshot.by_model.iter().take(10) {
            let prov = redact_secrets(&sanitize_terminal_text(row.provider.as_str()));
            let model = redact_secrets(&sanitize_terminal_text(row.model.as_str()));
            lines.push(format!(
                "  {prov}/{model:<32} {:>6} turns  {:>10} tok  {:>12}",
                row.usage.turn_count,
                row.usage.total_tokens,
                format_micro_usd(row.usage.cost.total_micro_usd, 4),
            ));
        }
    }

    if !snapshot.by_tool.is_empty() {
        lines.push(String::new());
        lines.push("Top Tools:".to_owned());
        for row in snapshot.by_tool.iter().take(10) {
            let tool = redact_secrets(&sanitize_terminal_text(row.tool_name.as_str()));
            lines.push(format!(
                "  {tool:<24} {:>6} calls  {:>5} err  avg {:>6}ms  max {:>6}ms",
                row.call_count, row.error_count, row.avg_duration_ms, row.max_duration_ms,
            ));
        }
    }

    lines.join("\n")
}

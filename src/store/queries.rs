//! Hybrid exact turn rollup queries (overall, model, provider, project, and time series).

use std::collections::BTreeMap;

use oms_model_catalog::CostBreakdown;
use rusqlite::{Connection, Row, types::Value};

use crate::{
    aiu::AiuSummary,
    error::StatsError,
    ids::{ModelKey, ProjectKey, ProviderKey},
    store::{
        calendar::bucket_for_timestamp,
        plan::{MAX_BREAKDOWN_GROUPS, QueryPlan, ratio_bps, signed_savings_bps},
        schema::{i64_to_u64, i64_to_u128, u64_to_i64},
        types::{
            ModelBreakdown, ProjectBreakdown, ProviderBreakdown, StatsFilter, TimeGranularity,
            TimeSeriesBucket, UsageRollup,
        },
    },
};

/// Checked `u128`/`u64` accumulator for folding turn rollup slices and raw turn rows.
#[derive(Debug, Clone, Default)]
struct TurnAccumulator {
    turn_count: u64,
    error_count: u64,
    input_tokens: u128,
    output_tokens: u128,
    cached_input_tokens: u128,
    cache_write_tokens: u128,
    reasoning_tokens: u128,
    total_tokens: u128,
    cost_input: u128,
    cost_output: u128,
    cost_cache_read: u128,
    cost_cache_write: u128,
    cost_total: u128,
    cost_uncached_input: u128,
    unpriced_turns: u64,
    reported_aiu_nano: u128,
    reported_aiu_turns: u64,
    aiu_missing_turns: u64,
    normalized_aiu_nano: u128,
    duration_sum_ms: u128,
    duration_count: u64,
    ttft_sum_ms: u128,
    ttft_count: u64,
    tps_output_tokens: u128,
    tps_duration_ms: u128,
    first_ts: Option<u64>,
    last_ts: Option<u64>,
}

impl TurnAccumulator {
    fn add_checked_u64(
        target: &mut u64,
        delta: u64,
        context: &'static str,
    ) -> Result<(), StatsError> {
        *target = target
            .checked_add(delta)
            .ok_or(StatsError::NumericOverflow { context })?;
        Ok(())
    }

    fn add_checked_u128(
        target: &mut u128,
        delta: u128,
        context: &'static str,
    ) -> Result<(), StatsError> {
        *target = target
            .checked_add(delta)
            .ok_or(StatsError::NumericOverflow { context })?;
        Ok(())
    }

    fn merge_row(&mut self, row: &TurnRowSlice) -> Result<(), StatsError> {
        Self::add_checked_u64(&mut self.turn_count, row.turn_count, "turn_count")?;
        Self::add_checked_u64(&mut self.error_count, row.error_count, "error_count")?;
        Self::add_checked_u128(&mut self.input_tokens, row.input_tokens, "input_tokens")?;
        Self::add_checked_u128(&mut self.output_tokens, row.output_tokens, "output_tokens")?;
        Self::add_checked_u128(
            &mut self.cached_input_tokens,
            row.cached_input_tokens.min(row.input_tokens),
            "cached_input_tokens",
        )?;
        Self::add_checked_u128(
            &mut self.cache_write_tokens,
            row.cache_write_tokens,
            "cache_write_tokens",
        )?;
        Self::add_checked_u128(
            &mut self.reasoning_tokens,
            row.reasoning_tokens,
            "reasoning_tokens",
        )?;
        Self::add_checked_u128(&mut self.total_tokens, row.total_tokens, "total_tokens")?;
        Self::add_checked_u128(&mut self.cost_input, row.cost_input, "cost_input")?;
        Self::add_checked_u128(&mut self.cost_output, row.cost_output, "cost_output")?;
        Self::add_checked_u128(
            &mut self.cost_cache_read,
            row.cost_cache_read,
            "cost_cache_read",
        )?;
        Self::add_checked_u128(
            &mut self.cost_cache_write,
            row.cost_cache_write,
            "cost_cache_write",
        )?;
        Self::add_checked_u128(&mut self.cost_total, row.cost_total, "cost_total")?;
        Self::add_checked_u128(
            &mut self.cost_uncached_input,
            row.cost_uncached_input,
            "cost_uncached_input",
        )?;
        Self::add_checked_u64(
            &mut self.unpriced_turns,
            row.unpriced_turns,
            "unpriced_turns",
        )?;
        Self::add_checked_u128(
            &mut self.reported_aiu_nano,
            row.reported_aiu_nano,
            "reported_aiu_nano",
        )?;
        Self::add_checked_u64(
            &mut self.reported_aiu_turns,
            row.reported_aiu_turns,
            "reported_aiu_turns",
        )?;
        Self::add_checked_u64(
            &mut self.aiu_missing_turns,
            row.aiu_missing_turns,
            "aiu_missing_turns",
        )?;
        Self::add_checked_u128(
            &mut self.normalized_aiu_nano,
            row.normalized_aiu_nano,
            "normalized_aiu_nano",
        )?;
        Self::add_checked_u128(
            &mut self.duration_sum_ms,
            row.duration_sum_ms,
            "duration_sum_ms",
        )?;
        Self::add_checked_u64(
            &mut self.duration_count,
            row.duration_count,
            "duration_count",
        )?;
        Self::add_checked_u128(&mut self.ttft_sum_ms, row.ttft_sum_ms, "ttft_sum_ms")?;
        Self::add_checked_u64(&mut self.ttft_count, row.ttft_count, "ttft_count")?;
        Self::add_checked_u128(
            &mut self.tps_output_tokens,
            row.tps_output_tokens,
            "tps_output_tokens",
        )?;
        Self::add_checked_u128(
            &mut self.tps_duration_ms,
            row.tps_duration_ms,
            "tps_duration_ms",
        )?;

        self.first_ts = Some(match self.first_ts {
            Some(prev) => prev.min(row.first_ts_ms),
            None => row.first_ts_ms,
        });
        self.last_ts = Some(match self.last_ts {
            Some(prev) => prev.max(row.last_ts_ms),
            None => row.last_ts_ms,
        });
        Ok(())
    }

    fn finish(self) -> UsageRollup {
        let successful_turns = self.turn_count.saturating_sub(self.error_count);
        let error_rate_bps = ratio_bps(u128::from(self.error_count), u128::from(self.turn_count));
        let clamped_cached = self.cached_input_tokens.min(self.input_tokens);
        let cache_hit_rate_bps = ratio_bps(clamped_cached, self.input_tokens);

        let actual_prompt_cost = self
            .cost_input
            .saturating_add(self.cost_cache_read)
            .saturating_add(self.cost_cache_write);
        let cache_savings_bps = signed_savings_bps(self.cost_uncached_input, actual_prompt_cost);

        let avg_duration_ms = if self.duration_count > 0 {
            let mean = self.duration_sum_ms / u128::from(self.duration_count);
            Some(u64::try_from(mean).unwrap_or(u64::MAX))
        } else {
            None
        };
        let avg_ttft_ms = if self.ttft_count > 0 {
            let mean = self.ttft_sum_ms / u128::from(self.ttft_count);
            Some(u64::try_from(mean).unwrap_or(u64::MAX))
        } else {
            None
        };
        let output_tokens_per_sec_x100 = self
            .tps_output_tokens
            .saturating_mul(100_000)
            .checked_div(self.tps_duration_ms)
            .map(|scaled| u64::try_from(scaled).unwrap_or(u64::MAX));

        UsageRollup {
            turn_count: self.turn_count,
            successful_turns,
            failed_turns: self.error_count,
            error_rate_bps,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            cached_input_tokens: self.cached_input_tokens,
            cache_write_tokens: self.cache_write_tokens,
            reasoning_tokens: self.reasoning_tokens,
            total_tokens: self.total_tokens,
            cache_hit_rate_bps,
            cache_savings_bps,
            cost: CostBreakdown {
                input_micro_usd: self.cost_input,
                output_micro_usd: self.cost_output,
                cache_read_micro_usd: self.cost_cache_read,
                cache_write_micro_usd: self.cost_cache_write,
                total_micro_usd: self.cost_total,
                long_context_applied: false,
            },
            uncached_input_cost_micro_usd: self.cost_uncached_input,
            unpriced_turns: self.unpriced_turns,
            aiu: AiuSummary {
                reported_nano_aiu: self.reported_aiu_nano,
                reported_turns: self.reported_aiu_turns,
                missing_billing_frame_turns: self.aiu_missing_turns,
                normalized_nano_aiu: self.normalized_aiu_nano,
            },
            avg_duration_ms,
            avg_ttft_ms,
            output_tokens_per_sec_x100,
            first_timestamp_unix_ms: self.first_ts,
            last_timestamp_unix_ms: self.last_ts,
        }
    }
}

struct TurnRowSlice {
    bucket_or_ts_ms: u64,
    project: String,
    provider: String,
    model: String,
    turn_count: u64,
    error_count: u64,
    input_tokens: u128,
    output_tokens: u128,
    cached_input_tokens: u128,
    cache_write_tokens: u128,
    reasoning_tokens: u128,
    total_tokens: u128,
    cost_input: u128,
    cost_output: u128,
    cost_cache_read: u128,
    cost_cache_write: u128,
    cost_total: u128,
    cost_uncached_input: u128,
    unpriced_turns: u64,
    reported_aiu_nano: u128,
    reported_aiu_turns: u64,
    aiu_missing_turns: u64,
    normalized_aiu_nano: u128,
    duration_sum_ms: u128,
    duration_count: u64,
    ttft_sum_ms: u128,
    ttft_count: u64,
    tps_output_tokens: u128,
    tps_duration_ms: u128,
    first_ts_ms: u64,
    last_ts_ms: u64,
}

fn visit_turn_slices<F>(
    conn: &Connection,
    filter: &StatsFilter,
    mut visitor: F,
) -> Result<(), StatsError>
where
    F: FnMut(TurnRowSlice) -> Result<(), StatsError>,
{
    let plan = QueryPlan::for_filter(filter)?;
    match plan {
        QueryPlan::RollupsOnly {
            bucket_min,
            bucket_max_excl,
        } => scan_turn_rollups(conn, filter, bucket_min, bucket_max_excl, &mut visitor),
        QueryPlan::RawOnly {
            start_incl,
            end_incl,
        } => scan_raw_turns(conn, filter, start_incl, end_incl, &mut visitor),
        QueryPlan::Hybrid {
            rollup_min,
            rollup_max_excl,
            left_raw,
            right_raw,
        } => {
            if let Some((left_start, left_end)) = left_raw {
                scan_raw_turns(conn, filter, Some(left_start), Some(left_end), &mut visitor)?;
            }
            scan_turn_rollups(
                conn,
                filter,
                Some(rollup_min),
                rollup_max_excl,
                &mut visitor,
            )?;
            if let Some((right_start, right_end)) = right_raw {
                scan_raw_turns(
                    conn,
                    filter,
                    Some(right_start),
                    Some(right_end),
                    &mut visitor,
                )?;
            }
            Ok(())
        }
    }
}

fn scan_turn_rollups<F>(
    conn: &Connection,
    filter: &StatsFilter,
    bucket_min: Option<u64>,
    bucket_max_excl: Option<u64>,
    visitor: &mut F,
) -> Result<(), StatsError>
where
    F: FnMut(TurnRowSlice) -> Result<(), StatsError>,
{
    let mut sql = String::from(
        "SELECT
            bucket_ms, project, provider, model,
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
        FROM hourly_turn_rollups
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
    append_dimension_filters(&mut sql, &mut bind_vals, filter, false)?;

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| StatsError::from_sqlite(&err))?;
    let mut rows = stmt
        .query(rusqlite::params_from_iter(bind_vals))
        .map_err(|err| StatsError::from_sqlite(&err))?;

    while let Some(row) = rows.next().map_err(|err| StatsError::from_sqlite(&err))? {
        visitor(decode_rollup_turn_row(row)?)?;
    }
    Ok(())
}

fn scan_raw_turns<F>(
    conn: &Connection,
    filter: &StatsFilter,
    start_incl: Option<u64>,
    end_incl: Option<u64>,
    visitor: &mut F,
) -> Result<(), StatsError>
where
    F: FnMut(TurnRowSlice) -> Result<(), StatsError>,
{
    let mut sql = String::from(
        "SELECT
            timestamp_unix_ms, project, provider, model,
            is_error,
            input_tokens, output_tokens, cached_input_tokens, cache_write_tokens,
            reasoning_tokens, total_tokens,
            cost_input_micro_usd, cost_output_micro_usd, cost_cache_read_micro_usd,
            cost_cache_write_micro_usd, cost_total_micro_usd, cost_uncached_input_micro_usd,
            cost_unpriced,
            reported_aiu_nano, aiu_missing, normalized_aiu_nano,
            duration_ms, ttft_ms
        FROM turns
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
    append_dimension_filters(&mut sql, &mut bind_vals, filter, true)?;

    let mut stmt = conn
        .prepare(&sql)
        .map_err(|err| StatsError::from_sqlite(&err))?;
    let mut rows = stmt
        .query(rusqlite::params_from_iter(bind_vals))
        .map_err(|err| StatsError::from_sqlite(&err))?;

    while let Some(row) = rows.next().map_err(|err| StatsError::from_sqlite(&err))? {
        visitor(decode_raw_turn_row(row)?)?;
    }
    Ok(())
}

fn append_dimension_filters(
    sql: &mut String,
    bind_vals: &mut Vec<Value>,
    filter: &StatsFilter,
    allow_session: bool,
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
    if let Some(role) = filter.agent_role {
        sql.push_str(" AND agent_role = ?");
        bind_vals.push(Value::Text(role.as_str().to_owned()));
    }
    if allow_session {
        if let Some(session_id) = filter.session_id {
            sql.push_str(" AND session_id = ?");
            bind_vals.push(Value::Integer(u64_to_i64(
                session_id.as_u64(),
                "session_id",
            )?));
        }
    }
    Ok(())
}

fn decode_rollup_turn_row(row: &Row<'_>) -> Result<TurnRowSlice, StatsError> {
    let get_i64 = |col: usize| -> Result<i64, StatsError> {
        row.get(col).map_err(|err| StatsError::from_sqlite(&err))
    };
    let get_str = |col: usize| -> Result<String, StatsError> {
        row.get(col).map_err(|err| StatsError::from_sqlite(&err))
    };

    Ok(TurnRowSlice {
        bucket_or_ts_ms: i64_to_u64(get_i64(0)?, "bucket_ms")?,
        project: get_str(1)?,
        provider: get_str(2)?,
        model: get_str(3)?,
        turn_count: i64_to_u64(get_i64(4)?, "turn_count")?,
        error_count: i64_to_u64(get_i64(5)?, "error_count")?,
        input_tokens: i64_to_u128(get_i64(6)?, "input_tokens")?,
        output_tokens: i64_to_u128(get_i64(7)?, "output_tokens")?,
        cached_input_tokens: i64_to_u128(get_i64(8)?, "cached_input_tokens")?,
        cache_write_tokens: i64_to_u128(get_i64(9)?, "cache_write_tokens")?,
        reasoning_tokens: i64_to_u128(get_i64(10)?, "reasoning_tokens")?,
        total_tokens: i64_to_u128(get_i64(11)?, "total_tokens")?,
        cost_input: i64_to_u128(get_i64(12)?, "cost_input")?,
        cost_output: i64_to_u128(get_i64(13)?, "cost_output")?,
        cost_cache_read: i64_to_u128(get_i64(14)?, "cost_cache_read")?,
        cost_cache_write: i64_to_u128(get_i64(15)?, "cost_cache_write")?,
        cost_total: i64_to_u128(get_i64(16)?, "cost_total")?,
        cost_uncached_input: i64_to_u128(get_i64(17)?, "cost_uncached_input")?,
        unpriced_turns: i64_to_u64(get_i64(18)?, "unpriced_turns")?,
        reported_aiu_nano: i64_to_u128(get_i64(19)?, "reported_aiu_nano")?,
        reported_aiu_turns: i64_to_u64(get_i64(20)?, "reported_aiu_turns")?,
        aiu_missing_turns: i64_to_u64(get_i64(21)?, "aiu_missing_turns")?,
        normalized_aiu_nano: i64_to_u128(get_i64(22)?, "normalized_aiu_nano")?,
        duration_sum_ms: i64_to_u128(get_i64(23)?, "duration_sum_ms")?,
        duration_count: i64_to_u64(get_i64(24)?, "duration_count")?,
        ttft_sum_ms: i64_to_u128(get_i64(25)?, "ttft_sum_ms")?,
        ttft_count: i64_to_u64(get_i64(26)?, "ttft_count")?,
        tps_output_tokens: i64_to_u128(get_i64(27)?, "tps_output_tokens")?,
        tps_duration_ms: i64_to_u128(get_i64(28)?, "tps_duration_ms")?,
        first_ts_ms: i64_to_u64(get_i64(29)?, "first_ts_ms")?,
        last_ts_ms: i64_to_u64(get_i64(30)?, "last_ts_ms")?,
    })
}

fn decode_raw_turn_row(row: &Row<'_>) -> Result<TurnRowSlice, StatsError> {
    let get_i64 = |col: usize| -> Result<i64, StatsError> {
        row.get(col).map_err(|err| StatsError::from_sqlite(&err))
    };
    let get_opt_i64 = |col: usize| -> Result<Option<i64>, StatsError> {
        row.get(col).map_err(|err| StatsError::from_sqlite(&err))
    };
    let get_str = |col: usize| -> Result<String, StatsError> {
        row.get(col).map_err(|err| StatsError::from_sqlite(&err))
    };

    let ts_ms = i64_to_u64(get_i64(0)?, "timestamp_unix_ms")?;
    let output_tokens = i64_to_u128(get_i64(6)?, "output_tokens")?;
    let reported_aiu_opt = get_opt_i64(18)?;
    let (reported_aiu_nano, reported_aiu_turns) = match reported_aiu_opt {
        Some(val) => (i64_to_u128(val, "reported_aiu_nano")?, 1),
        None => (0, 0),
    };
    let duration_opt = get_opt_i64(21)?;
    let (duration_sum_ms, duration_count, tps_output_tokens, tps_duration_ms) = match duration_opt {
        Some(dur) => {
            let dur_u128 = i64_to_u128(dur, "duration_ms")?;
            if dur_u128 > 0 {
                (dur_u128, 1, output_tokens, dur_u128)
            } else {
                (0, 1, 0, 0)
            }
        }
        None => (0, 0, 0, 0),
    };
    let ttft_opt = get_opt_i64(22)?;
    let (ttft_sum_ms, ttft_count) = match ttft_opt {
        Some(ttft) => (i64_to_u128(ttft, "ttft_ms")?, 1),
        None => (0, 0),
    };

    Ok(TurnRowSlice {
        bucket_or_ts_ms: ts_ms,
        project: get_str(1)?,
        provider: get_str(2)?,
        model: get_str(3)?,
        turn_count: 1,
        error_count: i64_to_u64(get_i64(4)?, "is_error")?,
        input_tokens: i64_to_u128(get_i64(5)?, "input_tokens")?,
        output_tokens,
        cached_input_tokens: i64_to_u128(get_i64(7)?, "cached_input_tokens")?,
        cache_write_tokens: i64_to_u128(get_i64(8)?, "cache_write_tokens")?,
        reasoning_tokens: i64_to_u128(get_i64(9)?, "reasoning_tokens")?,
        total_tokens: i64_to_u128(get_i64(10)?, "total_tokens")?,
        cost_input: i64_to_u128(get_i64(11)?, "cost_input")?,
        cost_output: i64_to_u128(get_i64(12)?, "cost_output")?,
        cost_cache_read: i64_to_u128(get_i64(13)?, "cost_cache_read")?,
        cost_cache_write: i64_to_u128(get_i64(14)?, "cost_cache_write")?,
        cost_total: i64_to_u128(get_i64(15)?, "cost_total")?,
        cost_uncached_input: i64_to_u128(get_i64(16)?, "cost_uncached_input")?,
        unpriced_turns: i64_to_u64(get_i64(17)?, "cost_unpriced")?,
        reported_aiu_nano,
        reported_aiu_turns,
        aiu_missing_turns: i64_to_u64(get_i64(19)?, "aiu_missing")?,
        normalized_aiu_nano: i64_to_u128(get_i64(20)?, "normalized_aiu_nano")?,
        duration_sum_ms,
        duration_count,
        ttft_sum_ms,
        ttft_count,
        tps_output_tokens,
        tps_duration_ms,
        first_ts_ms: ts_ms,
        last_ts_ms: ts_ms,
    })
}

pub(crate) fn query_overall_conn(
    conn: &Connection,
    filter: &StatsFilter,
) -> Result<UsageRollup, StatsError> {
    let mut acc = TurnAccumulator::default();
    visit_turn_slices(conn, filter, |slice| acc.merge_row(&slice))?;
    Ok(acc.finish())
}

pub(crate) fn query_by_model_conn(
    conn: &Connection,
    filter: &StatsFilter,
) -> Result<Vec<ModelBreakdown>, StatsError> {
    let mut groups: BTreeMap<(String, String), TurnAccumulator> = BTreeMap::new();
    visit_turn_slices(conn, filter, |slice| {
        let key = (slice.provider.clone(), slice.model.clone());
        if !groups.contains_key(&key) && groups.len() >= MAX_BREAKDOWN_GROUPS {
            return Err(StatsError::LimitExceeded {
                resource: "model_breakdown_groups",
                observed: u64::try_from(groups.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_BREAKDOWN_GROUPS).unwrap_or(u64::MAX),
            });
        }
        groups.entry(key).or_default().merge_row(&slice)
    })?;

    let mut out = Vec::with_capacity(groups.len());
    for ((provider_raw, model_raw), acc) in groups {
        out.push(ModelBreakdown {
            provider: ProviderKey::new(&provider_raw)?,
            model: ModelKey::new(&model_raw)?,
            usage: acc.finish(),
        });
    }
    out.sort_by(|left, right| {
        right
            .usage
            .cost
            .total_micro_usd
            .cmp(&left.usage.cost.total_micro_usd)
            .then_with(|| right.usage.total_tokens.cmp(&left.usage.total_tokens))
            .then_with(|| left.provider.cmp(&right.provider))
            .then_with(|| left.model.cmp(&right.model))
    });
    Ok(out)
}

pub(crate) fn query_by_provider_conn(
    conn: &Connection,
    filter: &StatsFilter,
) -> Result<Vec<ProviderBreakdown>, StatsError> {
    let mut groups: BTreeMap<String, TurnAccumulator> = BTreeMap::new();
    visit_turn_slices(conn, filter, |slice| {
        let key = slice.provider.clone();
        if !groups.contains_key(&key) && groups.len() >= MAX_BREAKDOWN_GROUPS {
            return Err(StatsError::LimitExceeded {
                resource: "provider_breakdown_groups",
                observed: u64::try_from(groups.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_BREAKDOWN_GROUPS).unwrap_or(u64::MAX),
            });
        }
        groups.entry(key).or_default().merge_row(&slice)
    })?;

    let mut out = Vec::with_capacity(groups.len());
    for (provider_raw, acc) in groups {
        out.push(ProviderBreakdown {
            provider: ProviderKey::new(&provider_raw)?,
            usage: acc.finish(),
        });
    }
    out.sort_by(|left, right| {
        right
            .usage
            .cost
            .total_micro_usd
            .cmp(&left.usage.cost.total_micro_usd)
            .then_with(|| right.usage.total_tokens.cmp(&left.usage.total_tokens))
            .then_with(|| left.provider.cmp(&right.provider))
    });
    Ok(out)
}

pub(crate) fn query_by_project_conn(
    conn: &Connection,
    filter: &StatsFilter,
) -> Result<Vec<ProjectBreakdown>, StatsError> {
    let mut groups: BTreeMap<String, TurnAccumulator> = BTreeMap::new();
    visit_turn_slices(conn, filter, |slice| {
        let key = slice.project.clone();
        if !groups.contains_key(&key) && groups.len() >= MAX_BREAKDOWN_GROUPS {
            return Err(StatsError::LimitExceeded {
                resource: "project_breakdown_groups",
                observed: u64::try_from(groups.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_BREAKDOWN_GROUPS).unwrap_or(u64::MAX),
            });
        }
        groups.entry(key).or_default().merge_row(&slice)
    })?;

    let mut out = Vec::with_capacity(groups.len());
    for (project_raw, acc) in groups {
        out.push(ProjectBreakdown {
            project: ProjectKey::new(&project_raw)?,
            usage: acc.finish(),
        });
    }
    out.sort_by(|left, right| {
        right
            .usage
            .cost
            .total_micro_usd
            .cmp(&left.usage.cost.total_micro_usd)
            .then_with(|| right.usage.total_tokens.cmp(&left.usage.total_tokens))
            .then_with(|| left.project.cmp(&right.project))
    });
    Ok(out)
}

pub(crate) fn query_time_series_conn(
    conn: &Connection,
    filter: &StatsFilter,
    granularity: TimeGranularity,
) -> Result<Vec<TimeSeriesBucket>, StatsError> {
    let mut buckets: BTreeMap<u64, (String, TurnAccumulator)> = BTreeMap::new();
    visit_turn_slices(conn, filter, |slice| {
        let (bucket_start, label) = bucket_for_timestamp(slice.bucket_or_ts_ms, granularity);
        if !buckets.contains_key(&bucket_start) && buckets.len() >= MAX_BREAKDOWN_GROUPS {
            return Err(StatsError::LimitExceeded {
                resource: "time_series_buckets",
                observed: u64::try_from(buckets.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_BREAKDOWN_GROUPS).unwrap_or(u64::MAX),
            });
        }
        let entry = buckets
            .entry(bucket_start)
            .or_insert_with(|| (label, TurnAccumulator::default()));
        entry.1.merge_row(&slice)
    })?;

    let mut out = Vec::with_capacity(buckets.len());
    for (bucket_start_unix_ms, (label, acc)) in buckets {
        out.push(TimeSeriesBucket {
            bucket_start_unix_ms,
            label,
            usage: acc.finish(),
        });
    }
    Ok(out)
}

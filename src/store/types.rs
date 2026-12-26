//! Domain records, query filters, rollup aggregates, and dashboard snapshot DTOs for
//! [`crate::StatsStore`].

use oms_contracts::{LogicalCallId, ProviderFinishReason, SessionId, TokenUsage, TurnId};
use oms_model_catalog::{CostBreakdown, ModelPricing, PricingCalculator, bundled_catalog};
use serde::{Deserialize, Serialize};

use crate::{
    aiu::{AiuNormalizationPolicy, AiuReport, AiuSummary},
    error::StatsError,
    ids::{ModelKey, ProjectKey, ProviderKey, StatsRecordId, ToolName},
};

/// Basis-point denominator (`10_000` bps = `100.00%`).
pub const BASIS_POINTS_DENOM: u32 = 10_000;

/// Maximum byte length of persisted error diagnostics per turn or tool call (`CS-37`).
pub const MAX_ERROR_SUMMARY_BYTES: usize = 512;

/// Logical role of the agent that produced a recorded turn.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole {
    /// Primary interactive or headless session agent.
    #[default]
    Main,
    /// Delegated task subagent.
    Subagent,
    /// Passive advisor / reviewer agent.
    Advisor,
    /// Off-transcript auxiliary call (title generation, compaction summary, judge query).
    SideChannel,
}

impl AgentRole {
    /// Canonical lowercase storage representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Subagent => "subagent",
            Self::Advisor => "advisor",
            Self::SideChannel => "side_channel",
        }
    }

    /// Parse canonical storage string fail-closed.
    pub fn parse(raw: &str) -> Result<Self, StatsError> {
        match raw {
            "main" => Ok(Self::Main),
            "subagent" => Ok(Self::Subagent),
            "advisor" => Ok(Self::Advisor),
            "side_channel" => Ok(Self::SideChannel),
            _ => Err(StatsError::storage(format!("unknown agent_role `{raw}`"))),
        }
    }
}

/// Canonical string encoding for [`ProviderFinishReason`].
pub(crate) const fn finish_reason_as_str(reason: ProviderFinishReason) -> &'static str {
    match reason {
        ProviderFinishReason::Stop => "stop",
        ProviderFinishReason::ToolCalls => "tool_calls",
        ProviderFinishReason::Length => "length",
        ProviderFinishReason::ContentFilter => "content_filter",
        ProviderFinishReason::Refusal => "refusal",
        ProviderFinishReason::Cancelled => "cancelled",
        ProviderFinishReason::Error => "error",
    }
}

/// Single model turn usage record ingested into [`crate::StatsStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnUsageRecord {
    /// Unique record identifier within `session_id` (enforces idempotent upserts).
    pub record_id: StatsRecordId,
    /// Owning session identifier.
    pub session_id: SessionId,
    /// Turn identifier within the session.
    pub turn_id: TurnId,
    /// Canonical project/workspace key.
    pub project: ProjectKey,
    /// Canonical provider key.
    pub provider: ProviderKey,
    /// Model identifier.
    pub model: ModelKey,
    /// Agent role (`main`, `subagent`, `advisor`, `side_channel`).
    pub agent_role: AgentRole,
    /// Turn timestamp in `UTC` Unix milliseconds.
    pub timestamp_unix_ms: u64,
    /// Optional total request duration in milliseconds.
    pub duration_ms: Option<u64>,
    /// Optional time-to-first-token latency in milliseconds.
    pub ttft_ms: Option<u64>,
    /// Token usage counters from `oms-contracts`.
    pub usage: TokenUsage,
    /// Separately billed cache-creation / cache-write tokens.
    pub cache_write_tokens: u64,
    /// Optional explicit exact `micro-USD` cost breakdown. When `None`, [`crate::StatsStore`]
    /// resolves pricing via `oms-model-catalog` (marking `cost_unpriced = true` if unknown).
    pub cost: Option<CostBreakdown>,
    /// Optional uncached prompt-input baseline cost in `micro-USD` for cache-savings accounting.
    ///
    /// When `None` and an explicit `cost` is supplied, defaults to the actual prompt cost
    /// (`input_micro_usd + cache_read_micro_usd + cache_write_micro_usd`) so omitted baselines
    /// remain neutral (`0 bps`) instead of producing spurious negative cache savings.
    pub uncached_input_cost_micro_usd: Option<u128>,
    /// Explicit marker indicating tokens were consumed on a model without a public rate card.
    pub cost_unpriced: bool,
    /// Server-reported AIU billing telemetry (if applicable).
    pub aiu: AiuReport,
    /// Terminal provider finish reason.
    pub finish_reason: ProviderFinishReason,
    /// Optional error diagnostic (automatically secret-redacted and capped on ingest).
    pub error_summary: Option<String>,
}

impl TurnUsageRecord {
    /// Price this turn using `pricing` from `oms-model-catalog` (updating both `cost` and
    /// `uncached_input_cost_micro_usd` using checked `u128` arithmetic).
    pub fn apply_pricing(&mut self, pricing: &ModelPricing) -> Result<(), StatsError> {
        let breakdown = PricingCalculator::calculate_with_cache_write(
            self.usage,
            self.cache_write_tokens,
            pricing,
        )
        .map_err(|err| StatsError::catalog(err.to_string()))?;

        let total_prompt_tokens = self
            .usage
            .input_tokens
            .checked_add(self.cache_write_tokens)
            .ok_or(StatsError::NumericOverflow {
                context: "prompt tokens for uncached baseline",
            })?;
        let uncached_usage = TokenUsage {
            input_tokens: total_prompt_tokens,
            output_tokens: 0,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        };
        let uncached_baseline = PricingCalculator::calculate(uncached_usage, pricing)
            .map_err(|err| StatsError::catalog(err.to_string()))?;

        self.cost = Some(breakdown);
        self.uncached_input_cost_micro_usd = Some(uncached_baseline.input_micro_usd);
        self.cost_unpriced = false;
        Ok(())
    }

    /// Resolve pricing automatically from `oms_model_catalog::bundled_catalog()` if `self.cost`
    /// is `None`. Returns `Ok(true)` when a catalog model with pricing metadata matched,
    /// `Ok(false)` otherwise (marking `cost_unpriced = true` when tokens were consumed).
    pub fn resolve_catalog_pricing(&mut self) -> Result<bool, StatsError> {
        if self.cost.is_some() {
            return Ok(true);
        }
        let catalog = bundled_catalog();
        if let Some(pricing) = catalog
            .find_model(self.provider.as_str(), self.model.as_str())
            .and_then(|catalog_model| catalog_model.pricing.as_ref())
        {
            self.apply_pricing(pricing)?;
            Ok(true)
        } else {
            let has_tokens = self.usage.input_tokens > 0
                || self.usage.output_tokens > 0
                || self.cache_write_tokens > 0
                || self.usage.reasoning_tokens > 0;
            if has_tokens {
                self.cost_unpriced = true;
            }
            Ok(false)
        }
    }

    /// Checked total token count (`input_tokens + output_tokens + cache_write_tokens`).
    ///
    /// Note: in `oms-contracts`, `cached_input_tokens` is a subset of `input_tokens`, and
    /// `reasoning_tokens` is tracked explicitly alongside `output_tokens`.
    pub fn total_tokens(&self) -> Result<u64, StatsError> {
        self.usage
            .input_tokens
            .checked_add(self.usage.output_tokens)
            .and_then(|acc| acc.checked_add(self.cache_write_tokens))
            .ok_or(StatsError::NumericOverflow {
                context: "TurnUsageRecord::total_tokens",
            })
    }

    /// Validate structural invariants fail-closed (`CS-34`).
    pub fn validate(&self) -> Result<(), StatsError> {
        if let (Some(duration), Some(ttft)) = (self.duration_ms, self.ttft_ms) {
            if ttft > duration {
                return Err(StatsError::invalid_input(
                    "ttft_ms",
                    format!("ttft_ms ({ttft}) cannot exceed duration_ms ({duration})"),
                ));
            }
        }
        if self.usage.cached_input_tokens > self.usage.input_tokens {
            return Err(StatsError::invalid_input(
                "cached_input_tokens",
                format!(
                    "cached_input_tokens ({}) cannot exceed input_tokens ({})",
                    self.usage.cached_input_tokens, self.usage.input_tokens
                ),
            ));
        }
        let _ = self.total_tokens()?;
        Ok(())
    }

    /// Resolve effective cost breakdown, uncached input baseline, unpriced flag, and normalized
    /// `nano-AIU` using `policy`.
    pub(crate) fn resolve_billing(
        &self,
        policy: &AiuNormalizationPolicy,
    ) -> Result<(CostBreakdown, u128, bool, u128), StatsError> {
        let mut cloned = self.clone();
        if cloned.cost.is_none() && !cloned.cost_unpriced {
            let _ = cloned.resolve_catalog_pricing()?;
        }
        let breakdown = cloned.cost.unwrap_or_default();
        let uncached_baseline = match cloned.uncached_input_cost_micro_usd {
            Some(explicit) => explicit,
            None => breakdown
                .input_micro_usd
                .checked_add(breakdown.cache_read_micro_usd)
                .and_then(|acc| acc.checked_add(breakdown.cache_write_micro_usd))
                .ok_or(StatsError::NumericOverflow {
                    context: "uncached_input_cost_micro_usd default",
                })?,
        };
        let normalized_aiu = policy.normalize_turn(
            cloned.aiu,
            breakdown.total_micro_usd,
            cloned.cost_unpriced,
            cloned.usage,
            cloned.cache_write_tokens,
        )?;
        Ok((
            breakdown,
            uncached_baseline,
            cloned.cost_unpriced,
            normalized_aiu,
        ))
    }
}

/// Single tool-call execution record ingested into [`crate::StatsStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    /// OMS-internal unique logical call ID within `session_id` (enforces idempotent upserts).
    pub call_id: LogicalCallId,
    /// Owning session identifier.
    pub session_id: SessionId,
    /// Turn identifier that proposed the tool call.
    pub turn_id: TurnId,
    /// Parent turn record identifier.
    pub record_id: StatsRecordId,
    /// Canonical project/workspace key.
    pub project: ProjectKey,
    /// Canonical provider key.
    pub provider: ProviderKey,
    /// Model identifier that emitted the call.
    pub model: ModelKey,
    /// Tool name (e.g. `"read"`, `"bash"`, `"grep"`).
    pub tool_name: ToolName,
    /// Execution timestamp in `UTC` Unix milliseconds.
    pub timestamp_unix_ms: u64,
    /// Execution latency in milliseconds.
    pub duration_ms: u64,
    /// Serialized argument byte size.
    pub args_bytes: u64,
    /// Serialized result byte size.
    pub result_bytes: u64,
    /// Whether the tool call succeeded.
    pub succeeded: bool,
    /// Optional failure code (redacted and capped on ingest).
    pub error_code: Option<String>,
}

/// Inclusive timestamp window for [`StatsFilter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TimeRange {
    /// Include all stored history.
    #[default]
    All,
    /// Include timestamps `>= start_unix_ms`.
    Since {
        /// Inclusive lower bound in `UTC` Unix milliseconds.
        start_unix_ms: u64,
    },
    /// Include timestamps in `start_unix_ms..=end_unix_ms`.
    Between {
        /// Inclusive lower bound in `UTC` Unix milliseconds.
        start_unix_ms: u64,
        /// Inclusive upper bound in `UTC` Unix milliseconds.
        end_unix_ms: u64,
    },
}

impl TimeRange {
    /// Validate that `start_unix_ms <= end_unix_ms` when bounded.
    pub fn validate(self) -> Result<(), StatsError> {
        if let Self::Between {
            start_unix_ms,
            end_unix_ms,
        } = self
        {
            if start_unix_ms > end_unix_ms {
                return Err(StatsError::invalid_input(
                    "time_range",
                    format!(
                        "start_unix_ms ({start_unix_ms}) must be <= end_unix_ms ({end_unix_ms})"
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Time-series bucket granularity for [`crate::StatsStore::query_time_series`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeGranularity {
    /// 1-hour `UTC` buckets (`YYYY-MM-DD HH:00Z`).
    Hourly,
    /// Calendar `UTC` day buckets (`YYYY-MM-DD`).
    #[default]
    Daily,
    /// Monday-start `UTC` week buckets (`YYYY-MM-DD`).
    Weekly,
    /// Calendar `UTC` month buckets (`YYYY-MM`).
    Monthly,
}

/// Query filter shared across overall, breakdown, session, and time-series queries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatsFilter {
    /// Inclusive timestamp window.
    pub time_range: TimeRange,
    /// Optional project filter.
    pub project: Option<ProjectKey>,
    /// Optional canonical provider filter.
    pub provider: Option<ProviderKey>,
    /// Optional model filter.
    pub model: Option<ModelKey>,
    /// Optional session filter.
    pub session_id: Option<SessionId>,
    /// Optional agent-role filter.
    pub agent_role: Option<AgentRole>,
}

/// Exact aggregated turn metrics over a filtered window or group.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageRollup {
    /// Total number of turns.
    pub turn_count: u64,
    /// Turns whose `finish_reason != Error` and no error was recorded.
    pub successful_turns: u64,
    /// Turns that terminated with an error.
    pub failed_turns: u64,
    /// Error rate in basis points (`0..=10_000`; `500` = `5.00%`).
    pub error_rate_bps: u32,
    /// Total prompt input tokens (including cached reads).
    pub input_tokens: u128,
    /// Total output tokens.
    pub output_tokens: u128,
    /// Total cached prompt read tokens.
    pub cached_input_tokens: u128,
    /// Total prompt cache write / creation tokens.
    pub cache_write_tokens: u128,
    /// Total reasoning / thinking tokens.
    pub reasoning_tokens: u128,
    /// Total billable tokens (`input_tokens + output_tokens + cache_write_tokens`).
    pub total_tokens: u128,
    /// Prompt cache hit rate in basis points (`0..=10_000`).
    pub cache_hit_rate_bps: u32,
    /// Prompt cache cost savings in signed basis points (negative when cache writes cost more than
    /// reads save).
    pub cache_savings_bps: i32,
    /// Exact `micro-USD` cost breakdown.
    pub cost: CostBreakdown,
    /// Hypothetical uncached prompt input cost in `micro-USD`.
    pub uncached_input_cost_micro_usd: u128,
    /// Turns with token usage whose model lacked a public rate card.
    pub unpriced_turns: u64,
    /// Server-reported and cross-provider normalized AIU summary.
    pub aiu: AiuSummary,
    /// Mean request duration in milliseconds (when at least one turn reported `duration_ms`).
    pub avg_duration_ms: Option<u64>,
    /// Mean time-to-first-token in milliseconds (when at least one turn reported `ttft_ms`).
    pub avg_ttft_ms: Option<u64>,
    /// Aggregate output throughput in hundredths of tokens/second (`output_tokens * 100_000 / duration_ms`).
    pub output_tokens_per_sec_x100: Option<u64>,
    /// Earliest turn timestamp in the aggregate.
    pub first_timestamp_unix_ms: Option<u64>,
    /// Latest turn timestamp in the aggregate.
    pub last_timestamp_unix_ms: Option<u64>,
}

impl UsageRollup {
    /// Error rate as a floating-point percentage (`0.0..=100.0`).
    pub fn error_rate_percent(&self) -> f64 {
        f64::from(self.error_rate_bps) / 100.0
    }

    /// Cache hit rate as a floating-point percentage (`0.0..=100.0`).
    pub fn cache_hit_rate_percent(&self) -> f64 {
        f64::from(self.cache_hit_rate_bps) / 100.0
    }

    /// Cache savings as a floating-point percentage (may be negative).
    pub fn cache_savings_percent(&self) -> f64 {
        f64::from(self.cache_savings_bps) / 100.0
    }
}

/// Aggregated usage breakdown for one `(provider, model)` pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelBreakdown {
    /// Canonical provider key.
    pub provider: ProviderKey,
    /// Model key.
    pub model: ModelKey,
    /// Aggregated usage metrics.
    pub usage: UsageRollup,
}

/// Aggregated usage breakdown for one canonical provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderBreakdown {
    /// Canonical provider key.
    pub provider: ProviderKey,
    /// Aggregated usage metrics.
    pub usage: UsageRollup,
}

/// Aggregated usage breakdown for one project/workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectBreakdown {
    /// Project key.
    pub project: ProjectKey,
    /// Aggregated usage metrics.
    pub usage: UsageRollup,
}

/// Aggregated execution statistics for one tool across sessions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolBreakdown {
    /// Tool name.
    pub tool_name: ToolName,
    /// Total invocations.
    pub call_count: u64,
    /// Failed invocations.
    pub error_count: u64,
    /// Error rate in basis points (`0..=10_000`).
    pub error_rate_bps: u32,
    /// Total latency across all calls in milliseconds.
    pub total_duration_ms: u128,
    /// Mean latency per call in milliseconds.
    pub avg_duration_ms: u64,
    /// Maximum single-call latency in milliseconds.
    pub max_duration_ms: u64,
    /// Total argument payload bytes.
    pub total_args_bytes: u128,
    /// Total result payload bytes.
    pub total_result_bytes: u128,
    /// Timestamp of the most recent invocation.
    pub last_used_unix_ms: u64,
}

/// Materialized per-session rollup summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRollup {
    /// Session identifier.
    pub session_id: SessionId,
    /// Primary project key for this session.
    pub project: ProjectKey,
    /// Earliest turn or tool timestamp in `UTC` Unix milliseconds.
    pub first_timestamp_unix_ms: u64,
    /// Latest turn or tool timestamp in `UTC` Unix milliseconds.
    pub last_timestamp_unix_ms: u64,
    /// Number of recorded turns.
    pub turn_count: u64,
    /// Number of failed turns.
    pub error_count: u64,
    /// Number of recorded tool calls.
    pub tool_call_count: u64,
    /// Number of failed tool calls.
    pub tool_error_count: u64,
    /// Total input tokens.
    pub input_tokens: u128,
    /// Total output tokens.
    pub output_tokens: u128,
    /// Total cached input tokens.
    pub cached_input_tokens: u128,
    /// Total cache write tokens.
    pub cache_write_tokens: u128,
    /// Total reasoning tokens.
    pub reasoning_tokens: u128,
    /// Total billable tokens.
    pub total_tokens: u128,
    /// Total exact cost in `micro-USD`.
    pub total_cost_micro_usd: u128,
    /// Unpriced turns in this session.
    pub unpriced_turns: u64,
    /// Server-reported and normalized AIU totals.
    pub aiu: AiuSummary,
    /// Sum of turn durations in milliseconds.
    pub total_turn_duration_ms: u128,
    /// Sum of tool execution durations in milliseconds.
    pub total_tool_duration_ms: u128,
}

/// Single time-series bucket returned by [`crate::StatsStore::query_time_series`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSeriesBucket {
    /// Inclusive bucket start timestamp in `UTC` Unix milliseconds.
    pub bucket_start_unix_ms: u64,
    /// Canonical `UTC` label (`YYYY-MM-DD`, `YYYY-MM-DD HH:00Z`, or `YYYY-MM`).
    pub label: String,
    /// Aggregated usage metrics in this bucket.
    pub usage: UsageRollup,
}

/// Report returned by [`crate::StatsStore::refresh_rollups`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollupRefreshReport {
    /// Number of dirty hourly buckets recomputed.
    pub refreshed_hours: usize,
    /// Number of dirty session rollups recomputed.
    pub refreshed_sessions: usize,
}

/// Complete snapshot consumed by terminal summary printers and the embedded HTML/SVG dashboard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DashboardSnapshot {
    /// Overall aggregated metrics for the query window.
    pub overall: UsageRollup,
    /// Time-series granularity used for [`Self::time_series`].
    pub granularity: TimeGranularity,
    /// Chronological time-series buckets (`bucket_start_unix_ms ASC`).
    pub time_series: Vec<TimeSeriesBucket>,
    /// Per-model breakdowns ordered by cost descending, then total tokens descending.
    pub by_model: Vec<ModelBreakdown>,
    /// Per-provider breakdowns ordered by cost descending.
    pub by_provider: Vec<ProviderBreakdown>,
    /// Per-project breakdowns ordered by cost descending.
    pub by_project: Vec<ProjectBreakdown>,
    /// Per-tool breakdowns ordered by call count descending.
    pub by_tool: Vec<ToolBreakdown>,
    /// Recent session rollups ordered by `last_timestamp_unix_ms DESC`.
    pub recent_sessions: Vec<SessionRollup>,
}

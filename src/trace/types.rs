//! Data structures for [`crate::TraceWaterfall`] span trees, parallel lanes, markers, and
//! critical-path analysis.

use oms_contracts::SessionId;
use serde::{Deserialize, Serialize};

use crate::ids::{ProjectKey, SpanId, ToolName, TrackId};

/// Maximum spans allowed inside a single [`TraceWaterfall`] (`CS-37`).
pub const MAX_TRACE_SPANS: usize = 10_000;

/// Maximum tracks (main + subagent/advisor lanes) allowed inside a single [`TraceWaterfall`]
/// (`CS-37`).
pub const MAX_TRACE_TRACKS: usize = 256;

/// Maximum point markers allowed inside a single [`TraceWaterfall`] (`CS-37`).
pub const MAX_TRACE_MARKERS: usize = 1_000;

/// Maximum nesting depth allowed for track hierarchies and span trees (`CS-37`).
pub const MAX_TRACE_DEPTH: usize = 16;

/// Maximum byte length of a span or track display label (`CS-37`).
pub const MAX_SPAN_LABEL_BYTES: usize = 128;

/// Maximum byte length of optional span detail metadata (`CS-37`).
pub const MAX_SPAN_DETAIL_BYTES: usize = 256;

/// Semantic category of a span inside a [`TraceWaterfall`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceSpanKind {
    /// End-to-end user turn enclosing model and tool spans.
    Turn,
    /// Provider inference request (supports optional `ttft_ms`).
    Model,
    /// Host or provider tool execution.
    Tool,
    /// Delegated subagent invocation (optionally linking to a child [`TrackId`]).
    Subagent,
    /// Asynchronous background job span.
    Background,
    /// Context compaction pass.
    Compaction,
}

impl TraceSpanKind {
    /// Short 3-letter uppercase tag used in compact terminal waterfalls.
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Turn => "TRN",
            Self::Model => "MOD",
            Self::Tool => "TOL",
            Self::Subagent => "SUB",
            Self::Background => "BKG",
            Self::Compaction => "CMP",
        }
    }

    /// Lowercase CSS/SVG class token.
    pub const fn css_class(self) -> &'static str {
        match self {
            Self::Turn => "turn",
            Self::Model => "model",
            Self::Tool => "tool",
            Self::Subagent => "subagent",
            Self::Background => "background",
            Self::Compaction => "compaction",
        }
    }
}

/// Point-in-time event rendered along a track header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceMarkerKind {
    /// Conversation context compaction event.
    Compaction,
    /// Active model switch.
    ModelChange,
    /// Operating mode change.
    ModeChange,
    /// Session reset boundary.
    Reset,
    /// Session exit or termination event.
    SessionExit,
}

impl TraceMarkerKind {
    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compaction => "compaction",
            Self::ModelChange => "model_change",
            Self::ModeChange => "mode_change",
            Self::Reset => "reset",
            Self::SessionExit => "session_exit",
        }
    }
}

/// Input specification for one track (main session, subagent, or advisor) fed into
/// [`crate::TraceWaterfallBuilder`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceTrackInput {
    /// Unique track identifier (e.g. `"main"`, `"scout-1"`).
    pub id: TrackId,
    /// Optional parent track identifier for nested subagent tracks.
    pub parent_track_id: Option<TrackId>,
    /// Display label for the track.
    pub label: String,
    /// Optional agent role or subagent name.
    pub agent_name: Option<String>,
    /// Optional model ID serving this track.
    pub model: Option<String>,
}

/// Input specification for one span fed into [`crate::TraceWaterfallBuilder`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSpanInput {
    /// Unique span identifier across the entire waterfall.
    pub id: SpanId,
    /// Optional parent span identifier forming the span tree.
    pub parent_id: Option<SpanId>,
    /// Track owning this span.
    pub track_id: TrackId,
    /// Semantic span kind.
    pub kind: TraceSpanKind,
    /// Concise display label (tool name, model ID, turn summary; automatically redacted & capped).
    pub label: String,
    /// Optional secondary detail (redacted & capped).
    pub detail: Option<String>,
    /// Inclusive start timestamp in `UTC` Unix milliseconds.
    pub start_unix_ms: u64,
    /// Inclusive end timestamp in `UTC` Unix milliseconds (must be `>= start_unix_ms`).
    pub end_unix_ms: u64,
    /// Optional time-to-first-token offset in milliseconds (must be `<= end_unix_ms - start_unix_ms`).
    pub ttft_ms: Option<u64>,
    /// Optional token count associated with this span.
    pub tokens: Option<u64>,
    /// Optional exact `micro-USD` cost associated with this span.
    pub cost_micro_usd: Option<u128>,
    /// Optional tool name (used to aggregate [`TraceToolStat`] for [`TraceSpanKind::Tool`]).
    pub tool_name: Option<ToolName>,
    /// Whether this span failed.
    pub is_error: bool,
    /// Whether the span's end timestamp was synthesized for an interrupted/unterminated execution.
    pub unterminated: bool,
    /// Optional child track spawned by a [`TraceSpanKind::Subagent`] span.
    pub child_track_id: Option<TrackId>,
}

/// Input specification for a point marker on a track.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceMarkerInput {
    /// Track owning this marker.
    pub track_id: TrackId,
    /// Event timestamp in `UTC` Unix milliseconds.
    pub time_unix_ms: u64,
    /// Marker category.
    pub kind: TraceMarkerKind,
    /// Display label (redacted & capped).
    pub label: String,
}

/// Resolved, validated span inside a built [`TraceWaterfall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSpan {
    /// Unique span identifier.
    pub id: SpanId,
    /// Optional parent span identifier.
    pub parent_id: Option<SpanId>,
    /// Owning track identifier.
    pub track_id: TrackId,
    /// Semantic span kind.
    pub kind: TraceSpanKind,
    /// Redacted, bounded display label.
    pub label: String,
    /// Optional redacted, bounded detail text.
    pub detail: Option<String>,
    /// Inclusive start timestamp in `UTC` Unix milliseconds.
    pub start_unix_ms: u64,
    /// Inclusive end timestamp in `UTC` Unix milliseconds.
    pub end_unix_ms: u64,
    /// Exact span duration (`end_unix_ms - start_unix_ms`).
    pub duration_ms: u64,
    /// Optional time-to-first-token latency in milliseconds.
    pub ttft_ms: Option<u64>,
    /// Optional token count.
    pub tokens: Option<u64>,
    /// Optional exact `micro-USD` cost.
    pub cost_micro_usd: Option<u128>,
    /// Optional tool name.
    pub tool_name: Option<ToolName>,
    /// Whether this span failed.
    pub is_error: bool,
    /// Whether this span lacked a clean closing event.
    pub unterminated: bool,
    /// Optional child track spawned by this span.
    pub child_track_id: Option<TrackId>,
    /// Nesting depth in the span parent tree (`0` for root spans).
    pub depth: usize,
    /// Assigned parallel execution lane within its track (`0`-based).
    pub lane: usize,
    /// Whether this span lies on the computed [`CriticalPath`].
    pub on_critical_path: bool,
}

/// Resolved point marker on a track.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceMarker {
    /// Event timestamp in `UTC` Unix milliseconds.
    pub time_unix_ms: u64,
    /// Marker kind.
    pub kind: TraceMarkerKind,
    /// Redacted, bounded display label.
    pub label: String,
}

/// One resolved track (main session or subagent lane) in DFS display order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceTrack {
    /// Unique track identifier.
    pub id: TrackId,
    /// Optional parent track identifier.
    pub parent_track_id: Option<TrackId>,
    /// Nesting depth in the track hierarchy (`0` for root tracks).
    pub depth: usize,
    /// Redacted, bounded display label.
    pub label: String,
    /// Optional agent name.
    pub agent_name: Option<String>,
    /// Optional model identifier.
    pub model: Option<String>,
    /// Number of concurrent visual lanes required by overlapping spans on this track (`>= 1` when
    /// non-empty).
    pub lane_count: usize,
    /// Spans belonging to this track, sorted chronologically.
    pub spans: Vec<TraceSpan>,
    /// Point markers belonging to this track, sorted chronologically.
    pub markers: Vec<TraceMarker>,
}

/// Longest non-overlapping active execution chain determining end-to-end latency.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CriticalPath {
    /// Ordered sequence of leaf execution [`SpanId`]s on the critical path.
    pub span_ids: Vec<SpanId>,
    /// Sum of durations along [`Self::span_ids`] in milliseconds.
    pub total_active_ms: u64,
    /// Share of total trace `wall_ms` covered by the critical path in basis points (`0..=10_000`).
    pub share_of_wall_bps: u32,
}

/// Per-tool latency and error aggregate across all tracks in one [`TraceWaterfall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceToolStat {
    /// Tool name.
    pub tool_name: String,
    /// Number of invocations.
    pub calls: u64,
    /// Failed invocations.
    pub errors: u64,
    /// Total duration across invocations in milliseconds.
    pub total_ms: u64,
    /// Maximum single-call duration in milliseconds.
    pub max_ms: u64,
}

/// Headline latency, token, and cost summary for a [`TraceWaterfall`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceSummary {
    /// Total trace wall clock (`ended_at_unix_ms - started_at_unix_ms`).
    pub wall_ms: u64,
    /// Wall time covered by the union of all span intervals across all tracks.
    pub active_ms: u64,
    /// Uncovered idle wall time (`wall_ms - active_ms`).
    pub idle_ms: u64,
    /// Summed duration of [`TraceSpanKind::Model`] spans.
    pub model_ms: u64,
    /// Summed duration of [`TraceSpanKind::Tool`] spans.
    pub tool_ms: u64,
    /// Summed duration of [`TraceSpanKind::Subagent`] spans.
    pub subagent_ms: u64,
    /// Count of [`TraceSpanKind::Turn`] spans.
    pub turn_count: u64,
    /// Count of [`TraceSpanKind::Model`] spans.
    pub model_call_count: u64,
    /// Count of [`TraceSpanKind::Tool`] spans.
    pub tool_call_count: u64,
    /// Count of spans marked `is_error = true`.
    pub error_count: u64,
    /// Number of non-root (subagent / nested) tracks.
    pub subagent_track_count: u64,
    /// Sum of token counts across spans.
    pub total_tokens: u128,
    /// Sum of exact `micro-USD` costs across spans.
    pub total_cost_micro_usd: u128,
    /// Per-tool aggregates ordered by `total_ms DESC`.
    pub tool_stats: Vec<TraceToolStat>,
}

/// Complete validated trace waterfall ready for terminal (`/trace`) or HTML/SVG rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceWaterfall {
    /// Owning session identifier.
    pub session_id: SessionId,
    /// Optional redacted session title.
    pub title: Option<String>,
    /// Optional project key.
    pub project: Option<ProjectKey>,
    /// Earliest timestamp across spans and markers (`UTC` Unix ms).
    pub started_at_unix_ms: u64,
    /// Latest timestamp across spans and markers (`UTC` Unix ms).
    pub ended_at_unix_ms: u64,
    /// Tracks in DFS hierarchy order.
    pub tracks: Vec<TraceTrack>,
    /// Computed critical-path bottleneck chain.
    pub critical_path: CriticalPath,
    /// Headline trace summary.
    pub summary: TraceSummary,
}

//! `oms-stats` — Cross-session `SQLite` WAL usage rollup engine, checked USD/AIU tracking,
//! bounded offline BPE-class tokenizer (`oms toks`), `/trace` waterfall builder & ASCII renderer,
//! and self-contained single-file HTML/CSS/SVG dashboard + optional loopback preview server.
//!
//! # RFC-0001 / RFC-0002 Guarantees
//! - `#![forbid(unsafe_code)]`: zero `unsafe` anywhere in the crate (`CS-15`, `CS-64`).
//! - **Private Storage (`0o700` dir / `0o600` files)**: refuses symlinked or non-regular database
//!   paths, sidecars, and parent directories, creates owner-only directories and files before
//!   `SQLite` opens them, and hardens WAL/SHM/journal sidecars.
//! - **Checked Integer Billing (`CS-36`)**: exact `u128` `micro-USD` (via `oms-model-catalog`)
//!   and `nano-AIU` arithmetic with fail-closed overflow checks.
//! - **Bounded Memory & Inputs (`CS-37`)**: streaming `64 KiB` chunk tokenizer with hard byte cap,
//!   bounded batch writes, bounded trace graphs, and bounded preview HTTP headers/connections.
//! - **Fail-Closed Redaction & XSS Prevention (`CS-54`, `R19`)**: scrubs credentials from errors,
//!   span details, logs, and HTML exports; renders single-file HTML/SVG with zero external CDN
//!   requests, strict `Content-Security-Policy` (`default-src 'none'`), and strict HTML escaping;
//!   binds the optional preview server strictly to `127.0.0.1` with DNS-rebinding `Host` checks.

#![forbid(unsafe_code)]

mod aiu;
mod dashboard;
mod error;
mod ids;
mod preview_server;
mod redact;
mod store;
mod tokenizer;
mod trace;

pub use aiu::{
    AiuNormalizationPolicy, AiuReport, AiuSummary, DEFAULT_MICRO_USD_PER_AIU, NANO_AIU_PER_AIU,
    format_micro_usd, format_nano_aiu,
};
pub use dashboard::{
    DASHBOARD_CSP, DashboardRenderInput, MAX_DASHBOARD_HTML_BYTES, MAX_DASHBOARD_TRACES,
    escape_html, render_dashboard_html, write_dashboard_html_file,
};
pub use error::StatsError;
pub use ids::{
    MAX_PROJECT_KEY_BYTES, MAX_STATS_ID_BYTES, ModelKey, ProjectKey, ProviderKey, SpanId,
    StatsRecordId, ToolName, TrackId,
};
pub use preview_server::{
    DEFAULT_MAX_PREVIEW_CONNECTIONS, DEFAULT_PREVIEW_TIMEOUT_MS, DashboardPreviewServer,
    MAX_HTTP_HEADER_BYTES, PreviewServerConfig,
};
pub use redact::{REDACTED_MARKER, redact_secrets};
pub use store::{
    AgentRole, BASIS_POINTS_DENOM, DEFAULT_STATS_DB_FILENAME, DashboardSnapshot,
    MAX_ERROR_BYTES as MAX_ERROR_SUMMARY_BYTES, MAX_INGEST_BATCH_LEN, ModelBreakdown,
    ProjectBreakdown, ProviderBreakdown, RollupRefreshReport, SessionRollup, StatsFilter,
    StatsStore, TimeGranularity, TimeRange, TimeSeriesBucket, ToolBreakdown, ToolCallRecord,
    TurnUsageRecord, UsageRollup, default_stats_db_path, format_stats_summary_text,
};
pub use tokenizer::{
    CustomCostEstimateRequest, DEFAULT_MAX_INPUT_BYTES, EncodingTokenCount, OfflineTokenizer,
    TokenCostEstimate, TokenEncoding, TokenSource, ToksReport, format_cost_estimate_line,
    format_toks_table,
};
pub use trace::{
    AsciiWaterfallOptions, CriticalPath, MAX_SPAN_DETAIL_BYTES, MAX_SPAN_LABEL_BYTES,
    MAX_TRACE_DEPTH, MAX_TRACE_MARKERS, MAX_TRACE_SPANS, MAX_TRACE_TRACKS, TraceMarker,
    TraceMarkerInput, TraceMarkerKind, TraceSpan, TraceSpanInput, TraceSpanKind, TraceSummary,
    TraceToolStat, TraceTrack, TraceTrackInput, TraceWaterfall, TraceWaterfallBuilder,
    render_waterfall_ascii,
};

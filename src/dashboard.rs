//! Self-contained single-file HTML/CSS/SVG local dashboard renderer (`zero` external CDN
//! requests, strict `Content-Security-Policy`, and strict `XSS` escaping).

mod escape;
mod svg;

use std::{
    fmt::{self, Write},
    fs,
    io::ErrorKind,
    path::Path,
};

pub use escape::escape_html;
pub(crate) use escape::escape_redacted_html;
use oms_platform_user::private;

use crate::{
    aiu::{format_micro_usd, format_nano_aiu},
    dashboard::svg::{
        render_model_share_svg, render_time_series_svg, write_trace_waterfall_svg_bounded,
    },
    error::StatsError,
    store::{DashboardSnapshot, calendar::format_utc_timestamp},
    trace::{AsciiWaterfallOptions, TraceWaterfall, write_waterfall_ascii_escaped_bounded},
};

/// Strict Content-Security-Policy embedded in every generated dashboard document and HTTP
/// preview response (forbids scripts, external origins, framing, and form submissions).
pub const DASHBOARD_CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'";

/// Maximum trace waterfalls embedded into a single HTML dashboard document (`CS-37`).
pub const MAX_DASHBOARD_TRACES: usize = 32;

/// Maximum rendered HTML document byte size written to disk or served (`8 MiB`, `CS-37`).
pub const MAX_DASHBOARD_HTML_BYTES: usize = 8 * 1024 * 1024;

/// Inputs required to render a self-contained single-file HTML/CSS/SVG stats dashboard.
#[derive(Debug, Clone)]
pub struct DashboardRenderInput {
    /// Document and page heading title (automatically secret-redacted and HTML-escaped).
    pub title: String,
    /// Aggregated stats snapshot from [`crate::StatsStore::build_dashboard_snapshot`].
    pub snapshot: DashboardSnapshot,
    /// Optional trace waterfalls rendered as inline SVG Gantt diagrams + expandable ASCII views.
    pub traces: Vec<TraceWaterfall>,
    /// Snapshot generation timestamp in `UTC` Unix milliseconds.
    pub generated_at_unix_ms: u64,
}

fn push_fmt(buf: &mut String, args: fmt::Arguments<'_>) {
    if buf.write_fmt(args).is_err() {
        // Writing to an in-memory String cannot fail.
    }
}

pub(crate) fn check_html_byte_limit(observed: usize, max_bytes: usize) -> Result<(), StatsError> {
    if observed > max_bytes {
        return Err(StatsError::LimitExceeded {
            resource: "dashboard_html_bytes",
            observed: u64::try_from(observed).unwrap_or(u64::MAX),
            max: u64::try_from(max_bytes).unwrap_or(u64::MAX),
        });
    }
    Ok(())
}

/// Render a self-contained single-file HTML/CSS/SVG dashboard document.
///
/// Guarantees:
/// - Zero external CDN requests, external stylesheets, external fonts, or `<script>` tags.
/// - Strict [`DASHBOARD_CSP`] `<meta>` policy (`default-src 'none'`).
/// - Every dynamic string is redacted for credentials and strictly escaped against `XSS`.
/// - Enforces [`MAX_DASHBOARD_HTML_BYTES`] incrementally while rendering traces and spans (`CS-37`).
pub fn render_dashboard_html(input: &DashboardRenderInput) -> Result<String, StatsError> {
    render_dashboard_html_with_limit(input, MAX_DASHBOARD_HTML_BYTES)
}

fn render_dashboard_html_with_limit(
    input: &DashboardRenderInput,
    max_bytes: usize,
) -> Result<String, StatsError> {
    if input.traces.len() > MAX_DASHBOARD_TRACES {
        return Err(StatsError::LimitExceeded {
            resource: "dashboard_traces",
            observed: u64::try_from(input.traces.len()).unwrap_or(u64::MAX),
            max: u64::try_from(MAX_DASHBOARD_TRACES).unwrap_or(u64::MAX),
        });
    }

    let safe_title = escape_redacted_html(if input.title.trim().is_empty() {
        "OMS Usage & Trace Dashboard"
    } else {
        input.title.trim()
    });
    let generated_label = escape_html(&format_utc_timestamp(input.generated_at_unix_ms));
    let overall = &input.snapshot.overall;

    let mut html = String::with_capacity(16_384.min(max_bytes));
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    push_fmt(
        &mut html,
        format_args!("<meta http-equiv=\"Content-Security-Policy\" content=\"{DASHBOARD_CSP}\">\n"),
    );
    push_fmt(&mut html, format_args!("<title>{safe_title}</title>\n"));
    html.push_str("<style>\n");
    html.push_str(EMBEDDED_DASHBOARD_CSS);
    html.push_str("\n</style>\n</head>\n<body>\n<main class=\"container\">\n");

    // Header
    push_fmt(
        &mut html,
        format_args!(
            "<header class=\"page-header\"><div><h1>{safe_title}</h1>\
             <p class=\"subtitle\">Self-contained local observability report · generated {generated_label}</p></div>\
             <div class=\"badge\">Offline · Zero External Requests</div></header>\n"
        ),
    );

    // KPI Cards
    let avg_latency = overall
        .avg_duration_ms
        .map_or_else(|| "-".to_owned(), |ms| format!("{ms} ms"));
    let avg_ttft = overall
        .avg_ttft_ms
        .map_or_else(|| "-".to_owned(), |ms| format!("{ms} ms"));
    html.push_str("<section class=\"kpi-grid\" aria-label=\"Summary Metrics\">\n");
    push_kpi_card(
        &mut html,
        "Total Spend (USD)",
        &format_micro_usd(overall.cost.total_micro_usd, 4),
        &format!("{} unpriced turns", overall.unpriced_turns),
    );
    push_kpi_card(
        &mut html,
        "Normalized AIU",
        &format_nano_aiu(overall.aiu.normalized_nano_aiu, 3),
        &format!("reported: {}", overall.aiu.format_reported(3)),
    );
    push_kpi_card(
        &mut html,
        "Total Tokens",
        &overall.total_tokens.to_string(),
        &format!(
            "in {} · out {} · reason {}",
            overall.input_tokens, overall.output_tokens, overall.reasoning_tokens
        ),
    );
    push_kpi_card(
        &mut html,
        "Prompt Cache",
        &format!("{:.1}% hit", overall.cache_hit_rate_percent()),
        &format!(
            "{:.1}% savings · {} write tok",
            overall.cache_savings_percent(),
            overall.cache_write_tokens
        ),
    );
    push_kpi_card(
        &mut html,
        "Turns & Reliability",
        &overall.turn_count.to_string(),
        &format!(
            "{} errors ({:.2}%)",
            overall.failed_turns,
            overall.error_rate_percent()
        ),
    );
    push_kpi_card(
        &mut html,
        "Latency / TTFT",
        &avg_latency,
        &format!("avg TTFT {avg_ttft}"),
    );
    html.push_str("</section>\n");

    // Time Series Chart
    html.push_str("<section class=\"panel\"><h2>Usage Over Time</h2>\n");
    html.push_str(&render_time_series_svg(&input.snapshot.time_series));
    html.push_str("</section>\n");

    // Model Share Chart + Table
    html.push_str("<section class=\"panel\"><h2>Model Breakdown</h2>\n");
    html.push_str(&render_model_share_svg(&input.snapshot.by_model));
    push_models_table(&mut html, &input.snapshot);
    html.push_str("</section>\n");

    // Projects & Tools Tables
    html.push_str("<div class=\"two-col\">\n");
    html.push_str("<section class=\"panel\"><h2>Project Breakdown</h2>\n");
    push_projects_table(&mut html, &input.snapshot);
    html.push_str("</section>\n");

    html.push_str("<section class=\"panel\"><h2>Tool Latency &amp; Reliability</h2>\n");
    push_tools_table(&mut html, &input.snapshot);
    html.push_str("</section>\n");
    html.push_str("</div>\n");

    // Recent Sessions Table
    html.push_str("<section class=\"panel\"><h2>Recent Sessions</h2>\n");
    push_sessions_table(&mut html, &input.snapshot);
    html.push_str("</section>\n");
    check_html_byte_limit(html.len(), max_bytes)?;

    // Trace Waterfalls (enforce the HTML byte cap incrementally per trace, track, marker, and span)
    if !input.traces.is_empty() {
        html.push_str("<section class=\"panel\"><h2>Trace Waterfalls</h2>\n");
        check_html_byte_limit(html.len(), max_bytes)?;
        let ascii_opts = AsciiWaterfallOptions::default();
        for trace in &input.traces {
            check_html_byte_limit(html.len(), max_bytes)?;
            let trace_title = trace
                .title
                .as_deref()
                .map_or_else(|| trace.session_id.to_string(), str::to_owned);
            let safe_trace_title = escape_redacted_html(&trace_title);
            let crit_pct = f64::from(trace.critical_path.share_of_wall_bps) / 100.0;
            push_fmt(
                &mut html,
                format_args!(
                    "<article class=\"trace-card\"><div class=\"trace-head\"><h3>{safe_trace_title}</h3>\
                     <span class=\"trace-meta\">wall {}ms · active {}ms · idle {}ms · critical {}ms ({crit_pct:.1}%) · cost {}</span></div>\n",
                    trace.summary.wall_ms,
                    trace.summary.active_ms,
                    trace.summary.idle_ms,
                    trace.critical_path.total_active_ms,
                    format_micro_usd(trace.summary.total_cost_micro_usd, 4),
                ),
            );
            check_html_byte_limit(html.len(), max_bytes)?;
            write_trace_waterfall_svg_bounded(&mut html, trace, max_bytes)?;
            html.push_str(
                "<details class=\"ascii-fold\"><summary>Compact Terminal View (/trace)</summary><pre>",
            );
            check_html_byte_limit(html.len(), max_bytes)?;
            write_waterfall_ascii_escaped_bounded(&mut html, trace, &ascii_opts, max_bytes)?;
            html.push_str("</pre></details></article>\n");
            check_html_byte_limit(html.len(), max_bytes)?;
        }
        html.push_str("</section>\n");
    }

    html.push_str("</main>\n</body>\n</html>\n");
    check_html_byte_limit(html.len(), max_bytes)?;

    Ok(html)
}

/// Atomically write a rendered dashboard HTML file with private owner-only permissions (`0o600` on
/// Unix / owner-only ACL on Windows), refusing symlinked targets or parent directories.
pub fn write_dashboard_html_file(path: &Path, html: &str) -> Result<(), StatsError> {
    if html.len() > MAX_DASHBOARD_HTML_BYTES {
        return Err(StatsError::LimitExceeded {
            resource: "dashboard_html_bytes",
            observed: u64::try_from(html.len()).unwrap_or(u64::MAX),
            max: u64::try_from(MAX_DASHBOARD_HTML_BYTES).unwrap_or(u64::MAX),
        });
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(StatsError::security_boundary(format!(
                "refusing to write dashboard to symlink `{}`",
                path.display()
            )));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            match fs::symlink_metadata(parent) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(StatsError::security_boundary(format!(
                            "refusing to write dashboard inside symlinked directory `{}`",
                            parent.display()
                        )));
                    }
                }
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    private::create_dir_all(parent).map_err(|create_err| {
                        StatsError::io(format!(
                            "failed to create dashboard directory `{}`: {create_err}",
                            parent.display()
                        ))
                    })?;
                }
                Err(err) => return Err(StatsError::from_io(&err)),
            }
        }
    }
    private::replace_file(path, html.as_bytes()).map_err(|err| StatsError::from_io(&err))
}

fn push_kpi_card(html: &mut String, label: &str, value: &str, detail: &str) {
    push_fmt(
        html,
        format_args!(
            "<div class=\"kpi-card\"><div class=\"kpi-label\">{}</div>\
             <div class=\"kpi-value\">{}</div><div class=\"kpi-detail\">{}</div></div>\n",
            escape_html(label),
            escape_html(value),
            escape_html(detail),
        ),
    );
}

fn push_models_table(html: &mut String, snapshot: &DashboardSnapshot) {
    if snapshot.by_model.is_empty() {
        return;
    }
    html.push_str(
        "<div class=\"table-wrap\"><table><thead><tr>\
        <th>Model</th><th class=\"num\">Turns</th><th class=\"num\">Err %</th>\
        <th class=\"num\">Tokens</th><th class=\"num\">Cache Hit</th>\
        <th class=\"num\">USD</th><th class=\"num\">AIU</th></tr></thead><tbody>\n",
    );
    for row in snapshot.by_model.iter().take(50) {
        let model_label =
            escape_redacted_html(&format!("{}/{}", row.provider.as_str(), row.model.as_str()));
        push_fmt(
            html,
            format_args!(
                "<tr><td>{model_label}</td><td class=\"num\">{}</td><td class=\"num\">{:.1}%</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{:.1}%</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{}</td></tr>\n",
                row.usage.turn_count,
                row.usage.error_rate_percent(),
                row.usage.total_tokens,
                row.usage.cache_hit_rate_percent(),
                format_micro_usd(row.usage.cost.total_micro_usd, 4),
                format_nano_aiu(row.usage.aiu.normalized_nano_aiu, 2),
            ),
        );
    }
    html.push_str("</tbody></table></div>\n");
}

fn push_projects_table(html: &mut String, snapshot: &DashboardSnapshot) {
    if snapshot.by_project.is_empty() {
        html.push_str("<p class=\"empty\">No project usage recorded.</p>\n");
        return;
    }
    html.push_str(
        "<div class=\"table-wrap\"><table><thead><tr>\
        <th>Project</th><th class=\"num\">Turns</th><th class=\"num\">Tokens</th>\
        <th class=\"num\">USD</th><th class=\"num\">AIU</th></tr></thead><tbody>\n",
    );
    for row in snapshot.by_project.iter().take(50) {
        let proj = escape_redacted_html(row.project.as_str());
        push_fmt(
            html,
            format_args!(
                "<tr><td>{proj}</td><td class=\"num\">{}</td><td class=\"num\">{}</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{}</td></tr>\n",
                row.usage.turn_count,
                row.usage.total_tokens,
                format_micro_usd(row.usage.cost.total_micro_usd, 4),
                format_nano_aiu(row.usage.aiu.normalized_nano_aiu, 2),
            ),
        );
    }
    html.push_str("</tbody></table></div>\n");
}

fn push_tools_table(html: &mut String, snapshot: &DashboardSnapshot) {
    if snapshot.by_tool.is_empty() {
        html.push_str("<p class=\"empty\">No tool executions recorded.</p>\n");
        return;
    }
    html.push_str(
        "<div class=\"table-wrap\"><table><thead><tr>\
        <th>Tool</th><th class=\"num\">Calls</th><th class=\"num\">Errors</th>\
        <th class=\"num\">Avg ms</th><th class=\"num\">Max ms</th></tr></thead><tbody>\n",
    );
    for row in snapshot.by_tool.iter().take(50) {
        let tool = escape_redacted_html(row.tool_name.as_str());
        push_fmt(
            html,
            format_args!(
                "<tr><td>{tool}</td><td class=\"num\">{}</td><td class=\"num\">{}</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{}</td></tr>\n",
                row.call_count, row.error_count, row.avg_duration_ms, row.max_duration_ms,
            ),
        );
    }
    html.push_str("</tbody></table></div>\n");
}

fn push_sessions_table(html: &mut String, snapshot: &DashboardSnapshot) {
    if snapshot.recent_sessions.is_empty() {
        html.push_str("<p class=\"empty\">No sessions recorded.</p>\n");
        return;
    }
    html.push_str(
        "<div class=\"table-wrap\"><table><thead><tr>\
        <th>Session</th><th>Project</th><th class=\"num\">Turns</th>\
        <th class=\"num\">Tools</th><th class=\"num\">Tokens</th>\
        <th class=\"num\">USD</th><th class=\"num\">AIU</th></tr></thead><tbody>\n",
    );
    for row in snapshot.recent_sessions.iter().take(50) {
        let sid = escape_html(&row.session_id.to_string());
        let proj = escape_redacted_html(row.project.as_str());
        push_fmt(
            html,
            format_args!(
                "<tr><td>{sid}</td><td>{proj}</td><td class=\"num\">{}</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{}</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{}</td></tr>\n",
                row.turn_count,
                row.tool_call_count,
                row.total_tokens,
                format_micro_usd(row.total_cost_micro_usd, 4),
                format_nano_aiu(row.aiu.normalized_nano_aiu, 2),
            ),
        );
    }
    html.push_str("</tbody></table></div>\n");
}

const EMBEDDED_DASHBOARD_CSS: &str = r"
:root {
  --bg: #0f1218;
  --surface: #171c25;
  --border: #273042;
  --text: #e6ecf5;
  --muted: #93a1b8;
  --accent: #4c9aff;
  --accent-soft: #264878;
  --crit: #f59e0b;
  --err: #ef4444;
  --tool: #10b981;
  --sub: #a855f7;
  --turn: #64748b;
}
@media (prefers-color-scheme: light) {
  :root {
    --bg: #f6f8fb;
    --surface: #ffffff;
    --border: #dce3ee;
    --text: #141b26;
    --muted: #5a687d;
    --accent: #1d6fe2;
    --accent-soft: #dceafb;
    --crit: #d97706;
    --err: #dc2626;
    --tool: #059669;
    --sub: #7c3aed;
    --turn: #94a3b8;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
.container { max-width: 1120px; margin: 0 auto; padding: 24px 20px 48px; }
.page-header {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 12px; margin-bottom: 20px;
}
.page-header h1 { margin: 0; font-size: 22px; }
.subtitle { margin: 4px 0 0; color: var(--muted); font-size: 13px; }
.badge {
  border: 1px solid var(--border); background: var(--surface);
  border-radius: 999px; padding: 4px 12px; font-size: 12px; color: var(--muted);
}
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px; margin-bottom: 20px;
}
.kpi-card, .panel {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
}
.kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 20px; font-weight: 600; margin: 4px 0; font-variant-numeric: tabular-nums; }
.kpi-detail { font-size: 12px; color: var(--muted); }
.panel { margin-bottom: 18px; }
.panel h2 { margin: 0 0 12px; font-size: 16px; }
.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
.table-wrap { overflow-x: auto; margin-top: 10px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }
th { color: var(--muted); font-weight: 600; font-size: 12px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.empty { color: var(--muted); font-style: italic; margin: 8px 0; }
.chart-svg, .waterfall-svg { width: 100%; height: auto; display: block; }
.grid-line { stroke: var(--border); stroke-dasharray: 3 3; stroke-width: 1; }
.axis-line { stroke: var(--border); stroke-width: 1.2; }
.axis-label, .row-label, .row-value, .span-label, .track-label {
  fill: var(--text); font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.axis-label { fill: var(--muted); }
.ts-bar, .share-bar { fill: var(--accent); }
.share-track { fill: var(--accent-soft); opacity: 0.45; }
.track-bg { fill: var(--border); opacity: 0.25; }
.track-label { font-weight: 700; }
.span-bar.kind-turn { fill: var(--turn); opacity: 0.55; }
.span-bar.kind-model { fill: var(--accent); }
.span-bar.kind-tool { fill: var(--tool); }
.span-bar.kind-subagent { fill: var(--sub); }
.span-bar.kind-background { fill: #0ea5e9; }
.span-bar.kind-compaction { fill: #eab308; }
.span-bar.critical { stroke: var(--crit); stroke-width: 2.5; }
.span-bar.error { fill: var(--err); }
.ttft-overlay { fill: #ffffff; opacity: 0.28; }
.trace-marker { fill: var(--crit); stroke: var(--bg); stroke-width: 1.5; }
.trace-card { border-top: 1px solid var(--border); padding-top: 12px; margin-top: 12px; }
.trace-card:first-of-type { border-top: none; padding-top: 0; margin-top: 0; }
.trace-head { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
.trace-head h3 { margin: 0; font-size: 14px; }
.trace-meta { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.ascii-fold { margin-top: 8px; }
.ascii-fold summary { cursor: pointer; color: var(--muted); font-size: 12px; }
.ascii-fold pre {
  background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
  padding: 10px; overflow-x: auto; font-size: 11px; line-height: 1.4;
}
";

#[cfg(test)]
mod tests {
    use oms_contracts::SessionId;

    use super::{DashboardRenderInput, render_dashboard_html_with_limit};
    use crate::{
        error::StatsError,
        ids::{SpanId, TrackId},
        store::{DashboardSnapshot, TimeGranularity, UsageRollup},
        trace::{TraceSpanInput, TraceSpanKind, TraceTrackInput, TraceWaterfallBuilder},
    };

    #[test]
    fn render_dashboard_html_aborts_incrementally_at_span_byte_limit() {
        let mut builder = TraceWaterfallBuilder::new(SessionId::new(1)).with_title("bounded-trace");
        builder
            .add_track(TraceTrackInput {
                id: TrackId::new("main").unwrap(),
                parent_track_id: None,
                label: "Main Agent".to_owned(),
                agent_name: None,
                model: None,
            })
            .unwrap();
        for idx in 0_u64..500 {
            builder
                .add_span(TraceSpanInput {
                    id: SpanId::new(format!("span-{idx}")).unwrap(),
                    parent_id: None,
                    track_id: TrackId::new("main").unwrap(),
                    kind: TraceSpanKind::Tool,
                    label: format!("run tool operation number {idx}"),
                    detail: Some(format!("detailed payload for span {idx}")),
                    start_unix_ms: 1_780_000_000_000 + idx * 10,
                    end_unix_ms: 1_780_000_000_000 + idx * 10 + 9,
                    ttft_ms: None,
                    tokens: None,
                    cost_micro_usd: None,
                    tool_name: None,
                    is_error: false,
                    unterminated: false,
                    child_track_id: None,
                })
                .unwrap();
        }
        let trace = builder.build().unwrap();
        let input = DashboardRenderInput {
            title: "Incremental Cap".to_owned(),
            snapshot: DashboardSnapshot {
                overall: UsageRollup::default(),
                granularity: TimeGranularity::Daily,
                time_series: Vec::new(),
                by_model: Vec::new(),
                by_provider: Vec::new(),
                by_project: Vec::new(),
                by_tool: Vec::new(),
                recent_sessions: Vec::new(),
            },
            traces: vec![trace],
            generated_at_unix_ms: 1_780_000_010_000,
        };

        let cap = 32 * 1024;
        let err = render_dashboard_html_with_limit(&input, cap).unwrap_err();
        match err {
            StatsError::LimitExceeded {
                resource,
                observed,
                max,
            } => {
                assert_eq!(resource, "dashboard_html_bytes");
                assert_eq!(max, cap as u64);
                assert!(observed > cap as u64);
                assert!(
                    observed < (cap + 8 * 1024) as u64,
                    "expected incremental abort near cap ({cap}), observed {observed}"
                );
            }
            other => panic!("expected LimitExceeded, got {other:?}"),
        }
    }
}

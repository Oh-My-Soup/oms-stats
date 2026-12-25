//! Compact terminal/ASCII waterfall renderer for `/trace` and `oms stats`.
//!
//! Every user-controlled label is passed through `oms_sdk::sanitize_terminal_text` so untrusted
//! tool outputs or titles cannot inject ANSI escape sequences or bidirectional overrides.

use std::collections::BTreeMap;

use oms_sdk::sanitize_terminal_text;

use crate::{
    aiu::format_micro_usd,
    redact::redact_secrets,
    trace::types::{TraceSpan, TraceSpanKind, TraceWaterfall},
};

/// Minimum rendered terminal width (columns).
const MIN_ASCII_WIDTH: usize = 48;

/// Maximum rendered terminal width (columns).
const MAX_ASCII_WIDTH: usize = 240;

/// Configuration options for [`render_waterfall_ascii`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsciiWaterfallOptions {
    /// Target total column width (clamped to `48..=240`, default `96`).
    pub width: usize,
    /// Include the critical-path chain summary footer.
    pub show_critical_path: bool,
    /// Include track point markers (compaction, model changes, exits).
    pub show_markers: bool,
    /// Include the per-tool latency breakdown table.
    pub show_tool_stats: bool,
}

impl Default for AsciiWaterfallOptions {
    fn default() -> Self {
        Self {
            width: 96,
            show_critical_path: true,
            show_markers: true,
            show_tool_stats: true,
        }
    }
}

/// Render a [`TraceWaterfall`] as a compact, pure-ASCII terminal diagram suitable for `/trace`
/// and `oms stats`.
pub fn render_waterfall_ascii(
    waterfall: &TraceWaterfall,
    options: &AsciiWaterfallOptions,
) -> String {
    let total_width = options.width.clamp(MIN_ASCII_WIDTH, MAX_ASCII_WIDTH);
    let label_col_width = (total_width / 3).clamp(20, 38);
    let meta_col_width = 18_usize;
    // Layout: `<label_col> |<bar_col>| <meta_col>`
    let bar_width = total_width
        .saturating_sub(label_col_width)
        .saturating_sub(meta_col_width)
        .saturating_sub(4)
        .max(12);

    let mut lines = Vec::new();
    let title_part = waterfall.title.as_deref().map_or_else(String::new, |raw| {
        format!(" - {}", redact_secrets(&sanitize_terminal_text(raw)))
    });
    lines.push(format!("Trace {}{}", waterfall.session_id, title_part));

    let crit_pct = f64::from(waterfall.critical_path.share_of_wall_bps) / 100.0;
    lines.push(format!(
        "wall {}ms | active {}ms | idle {}ms | model {}ms | tool {}ms | crit {}ms ({crit_pct:.1}%)",
        waterfall.summary.wall_ms,
        waterfall.summary.active_ms,
        waterfall.summary.idle_ms,
        waterfall.summary.model_ms,
        waterfall.summary.tool_ms,
        waterfall.critical_path.total_active_ms,
    ));
    lines.push(format!(
        "turns {} | model calls {} | tool calls {} | errors {} | tokens {} | cost {}",
        waterfall.summary.turn_count,
        waterfall.summary.model_call_count,
        waterfall.summary.tool_call_count,
        waterfall.summary.error_count,
        waterfall.summary.total_tokens,
        format_micro_usd(waterfall.summary.total_cost_micro_usd, 6),
    ));

    // Timeline ruler header.
    let ruler = format_ruler(bar_width, waterfall.summary.wall_ms);
    lines.push(format!(
        "{:<label_col_width$} |{ruler}| {:<meta_col_width$}",
        "SPAN", "DURATION / COST",
    ));
    lines.push("-".repeat(total_width));

    // Collect span lookup for critical path footer.
    let mut span_lookup: BTreeMap<&str, &TraceSpan> = BTreeMap::new();

    for track in &waterfall.tracks {
        let indent = "  ".repeat(track.depth.min(6));
        let track_label = redact_secrets(&sanitize_terminal_text(&track.label));
        let lane_suffix = if track.lane_count > 1 {
            format!(" [{} parallel lanes]", track.lane_count)
        } else {
            String::new()
        };
        let model_suffix = track.model.as_deref().map_or_else(String::new, |mdl| {
            format!(" ({})", redact_secrets(&sanitize_terminal_text(mdl)))
        });
        lines.push(format!(
            "{indent}@ {track_label}{model_suffix}{lane_suffix}"
        ));

        for span in &track.spans {
            span_lookup.insert(span.id.as_str(), span);
            let span_indent = "  ".repeat(track.depth.saturating_add(span.depth).min(6));
            let crit_mark = if span.on_critical_path { "*" } else { " " };
            let err_mark = if span.is_error { "!" } else { " " };
            let lane_prefix = if track.lane_count > 1 {
                format!("L{} ", span.lane)
            } else {
                String::new()
            };
            let clean_label = redact_secrets(&sanitize_terminal_text(&span.label));
            let raw_left = format!(
                "{span_indent}{crit_mark}{err_mark}[{}] {lane_prefix}{clean_label}",
                span.kind.short_tag(),
            );
            let fitted_left = fit_columns(&raw_left, label_col_width);
            let bar = render_span_bar(
                span,
                waterfall.started_at_unix_ms,
                waterfall.summary.wall_ms,
                bar_width,
            );
            let meta = format_span_meta(span);
            lines.push(format!("{fitted_left} |{bar}| {meta}"));
        }

        if options.show_markers && !track.markers.is_empty() {
            for marker in &track.markers {
                let rel_ms = marker
                    .time_unix_ms
                    .saturating_sub(waterfall.started_at_unix_ms);
                let clean_marker = redact_secrets(&sanitize_terminal_text(&marker.label));
                lines.push(format!(
                    "{indent}  +{rel_ms}ms [{}] {clean_marker}",
                    marker.kind.as_str(),
                ));
            }
        }
    }

    lines.push("-".repeat(total_width));
    lines.push("Legend: * critical path (#)  = active span  . TTFT wait  ! error".to_owned());

    if options.show_critical_path && !waterfall.critical_path.span_ids.is_empty() {
        let mut chain_parts = Vec::with_capacity(waterfall.critical_path.span_ids.len());
        for span_id in &waterfall.critical_path.span_ids {
            if let Some(span) = span_lookup.get(span_id.as_str()) {
                let clean = redact_secrets(&sanitize_terminal_text(&span.label));
                chain_parts.push(format!("{clean} ({}ms)", span.duration_ms));
            } else {
                chain_parts.push(redact_secrets(&sanitize_terminal_text(span_id.as_str())));
            }
        }
        lines.push(format!("Critical path: {}", chain_parts.join(" -> ")));
    }

    if options.show_tool_stats && !waterfall.summary.tool_stats.is_empty() {
        lines.push(String::new());
        lines.push("Tool Latency Breakdown:".to_owned());
        for stat in waterfall.summary.tool_stats.iter().take(10) {
            let clean_tool = redact_secrets(&sanitize_terminal_text(&stat.tool_name));
            lines.push(format!(
                "  {clean_tool:<24} {:>4} calls  {:>3} err  total {:>6}ms  max {:>6}ms",
                stat.calls, stat.errors, stat.total_ms, stat.max_ms,
            ));
        }
    }

    lines.join("\n")
}

fn format_ruler(bar_width: usize, wall_ms: u64) -> String {
    let left_label = "0ms";
    let right_label = format!("{wall_ms}ms");
    let needed = left_label.len().saturating_add(right_label.len());
    if bar_width <= needed {
        return fit_columns(&right_label, bar_width);
    }
    let gap = bar_width.saturating_sub(needed);
    format!("{left_label}{}{right_label}", " ".repeat(gap))
}

fn render_span_bar(
    span: &TraceSpan,
    trace_start_ms: u64,
    wall_ms: u64,
    bar_width: usize,
) -> String {
    if bar_width == 0 {
        return String::new();
    }
    let rel_start = span.start_unix_ms.saturating_sub(trace_start_ms);
    let rel_end = span.end_unix_ms.saturating_sub(trace_start_ms);

    let (start_col, end_col) = if wall_ms == 0 {
        (0_usize, 1_usize.min(bar_width))
    } else {
        let start_scaled = u128::from(rel_start)
            .saturating_mul(u128::try_from(bar_width).unwrap_or(1))
            / u128::from(wall_ms);
        let end_scaled = u128::from(rel_end)
            .saturating_mul(u128::try_from(bar_width).unwrap_or(1))
            .saturating_add(u128::from(wall_ms).saturating_sub(1))
            / u128::from(wall_ms);

        let start_idx = usize::try_from(start_scaled)
            .unwrap_or(bar_width.saturating_sub(1))
            .min(bar_width.saturating_sub(1));
        let end_idx = usize::try_from(end_scaled)
            .unwrap_or(bar_width)
            .clamp(start_idx.saturating_add(1), bar_width);
        (start_idx, end_idx)
    };

    let ttft_cols = match (span.kind, span.ttft_ms) {
        (TraceSpanKind::Model, Some(ttft)) if span.duration_ms > 0 && ttft > 0 => {
            let bar_cols = end_col.saturating_sub(start_col);
            let scaled = u128::from(ttft).saturating_mul(u128::try_from(bar_cols).unwrap_or(0))
                / u128::from(span.duration_ms);
            usize::try_from(scaled)
                .unwrap_or(0)
                .min(bar_cols.saturating_sub(1))
        }
        _ => 0,
    };

    let active_char = if span.is_error {
        '!'
    } else if span.on_critical_path {
        '#'
    } else if span.kind == TraceSpanKind::Turn {
        '-'
    } else {
        '='
    };

    let mut bar = String::with_capacity(bar_width);
    for col in 0..bar_width {
        if col < start_col || col >= end_col {
            bar.push(' ');
        } else if col < start_col.saturating_add(ttft_cols) {
            bar.push('.');
        } else {
            bar.push(active_char);
        }
    }
    bar
}

fn format_span_meta(span: &TraceSpan) -> String {
    let mut parts = vec![format!("{}ms", span.duration_ms)];
    if let Some(ttft) = span.ttft_ms {
        parts.push(format!("ttft:{ttft}ms"));
    }
    if let Some(tokens) = span.tokens {
        parts.push(format!("{tokens}tok"));
    }
    if let Some(cost) = span.cost_micro_usd {
        if cost > 0 {
            parts.push(format_micro_usd(cost, 4));
        }
    }
    if span.unterminated {
        parts.push("open".to_owned());
    }
    parts.join(" ")
}

fn fit_columns(text: &str, width: usize) -> String {
    let char_count = text.chars().count();
    if char_count <= width {
        let pad = width.saturating_sub(char_count);
        return format!("{text}{}", " ".repeat(pad));
    }
    if width <= 3 {
        return text.chars().take(width).collect();
    }
    let truncated: String = text.chars().take(width.saturating_sub(3)).collect();
    format!("{truncated}...")
}

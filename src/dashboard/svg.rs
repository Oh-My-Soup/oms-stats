//! Self-contained inline `SVG` chart renderers (time-series bar chart, model cost-share bars,
//! and trace waterfall Gantt diagram with critical-path highlighting).
//!
//! Uses pure checked integer geometry (`u32`/`u128`) and passes every label through
//! [`escape_redacted_html`] so generated SVGs require zero external assets and cannot inject HTML.

use std::fmt::{self, Write};

use crate::{
    aiu::format_micro_usd,
    dashboard::{
        check_html_byte_limit,
        escape::{
            escape_html, escape_redacted_html, escape_redacted_truncated_html, truncate_chars,
        },
    },
    error::StatsError,
    redact::redact_secrets,
    store::{ModelBreakdown, TimeSeriesBucket},
    trace::{TraceSpanKind, TraceWaterfall},
};

fn push_fmt(buf: &mut String, args: fmt::Arguments<'_>) {
    if buf.write_fmt(args).is_err() {
        // Writing to an in-memory String cannot fail.
    }
}

/// Render a responsive inline SVG time-series bar chart over `buckets`.
pub(crate) fn render_time_series_svg(buckets: &[TimeSeriesBucket]) -> String {
    if buckets.is_empty() {
        return "<p class=\"empty\">No time-series data recorded in this range.</p>".to_owned();
    }

    let width: u32 = 860;
    let height: u32 = 220;
    let pad_left: u32 = 56;
    let pad_right: u32 = 16;
    let pad_top: u32 = 20;
    let pad_bottom: u32 = 38;
    let plot_width = width.saturating_sub(pad_left).saturating_sub(pad_right);
    let plot_height = height.saturating_sub(pad_top).saturating_sub(pad_bottom);

    let max_tokens = buckets
        .iter()
        .map(|bucket| bucket.usage.total_tokens)
        .max()
        .unwrap_or(0)
        .max(1);

    let visible: &[TimeSeriesBucket] = if buckets.len() > 60 {
        let start_idx = buckets.len().saturating_sub(60);
        buckets.get(start_idx..).unwrap_or(buckets)
    } else {
        buckets
    };

    let count = u32::try_from(visible.len()).unwrap_or(1).max(1);
    let slot_width = (plot_width / count).max(4);
    let bar_width = slot_width.saturating_sub(2).max(2);

    let mut svg = String::with_capacity(2048);
    push_fmt(
        &mut svg,
        format_args!(
            "<svg class=\"chart-svg\" viewBox=\"0 0 {width} {height}\" role=\"img\" aria-label=\"Token usage over time\">"
        ),
    );

    // Horizontal grid lines (0%, 50%, 100%).
    let mid_y = pad_top.saturating_add(plot_height / 2);
    let base_y = pad_top.saturating_add(plot_height);
    let right_x = width.saturating_sub(pad_right);
    push_fmt(
        &mut svg,
        format_args!(
            "<line class=\"grid-line\" x1=\"{pad_left}\" y1=\"{pad_top}\" x2=\"{right_x}\" y2=\"{pad_top}\"/>\
             <line class=\"grid-line\" x1=\"{pad_left}\" y1=\"{mid_y}\" x2=\"{right_x}\" y2=\"{mid_y}\"/>\
             <line class=\"axis-line\" x1=\"{pad_left}\" y1=\"{base_y}\" x2=\"{right_x}\" y2=\"{base_y}\"/>"
        ),
    );
    push_fmt(
        &mut svg,
        format_args!(
            "<text class=\"axis-label\" x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>\
             <text class=\"axis-label\" x=\"{}\" y=\"{}\" text-anchor=\"end\">0</text>",
            pad_left.saturating_sub(6),
            pad_top.saturating_add(4),
            format_compact_u128(max_tokens),
            pad_left.saturating_sub(6),
            base_y.saturating_add(4),
        ),
    );

    let label_stride = (count / 6).max(1);
    for (idx, bucket) in visible.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let x_pos = pad_left.saturating_add(idx_u32.saturating_mul(slot_width));
        let bar_height = scale_u128_to_u32(bucket.usage.total_tokens, max_tokens, plot_height);
        let clamped_height = if bucket.usage.total_tokens > 0 {
            bar_height.max(2)
        } else {
            0
        };
        let y_pos = base_y.saturating_sub(clamped_height);
        let safe_label = escape_redacted_html(&bucket.label);
        let cost_text = format_micro_usd(bucket.usage.cost.total_micro_usd, 4);
        let tooltip = format!(
            "{safe_label}: {} tokens, {} turns, {cost_text}",
            bucket.usage.total_tokens, bucket.usage.turn_count
        );

        push_fmt(
            &mut svg,
            format_args!(
                "<rect class=\"ts-bar\" x=\"{x_pos}\" y=\"{y_pos}\" width=\"{bar_width}\" height=\"{clamped_height}\" rx=\"2\">\
                 <title>{tooltip}</title></rect>"
            ),
        );

        let show_tick = idx_u32 % label_stride == 0 || idx.saturating_add(1) == visible.len();
        if show_tick {
            let text_x = x_pos.saturating_add(bar_width / 2);
            let text_y = base_y.saturating_add(18);
            push_fmt(
                &mut svg,
                format_args!(
                    "<text class=\"axis-label\" x=\"{text_x}\" y=\"{text_y}\" text-anchor=\"middle\">{safe_label}</text>"
                ),
            );
        }
    }

    svg.push_str("</svg>");
    svg
}

/// Render an inline horizontal SVG bar chart of top models by USD spend (or tokens when all costs
/// are zero).
pub(crate) fn render_model_share_svg(models: &[ModelBreakdown]) -> String {
    if models.is_empty() {
        return "<p class=\"empty\">No model usage recorded in this range.</p>".to_owned();
    }

    let top = models.get(..models.len().min(10)).unwrap_or(models);
    let any_cost = top.iter().any(|item| item.usage.cost.total_micro_usd > 0);
    let max_metric = top
        .iter()
        .map(|item| {
            if any_cost {
                item.usage.cost.total_micro_usd
            } else {
                item.usage.total_tokens
            }
        })
        .max()
        .unwrap_or(1)
        .max(1);

    let width: u32 = 860;
    let row_height: u32 = 28;
    let pad_top: u32 = 12;
    let height = pad_top
        .saturating_add(
            u32::try_from(top.len())
                .unwrap_or(1)
                .saturating_mul(row_height),
        )
        .saturating_add(12);
    let label_width: u32 = 240;
    let value_width: u32 = 130;
    let bar_max_width = width
        .saturating_sub(label_width)
        .saturating_sub(value_width)
        .saturating_sub(24);

    let mut svg = String::with_capacity(1024);
    push_fmt(
        &mut svg,
        format_args!(
            "<svg class=\"chart-svg\" viewBox=\"0 0 {width} {height}\" role=\"img\" aria-label=\"Top models share\">"
        ),
    );

    for (idx, item) in top.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let row_y = pad_top.saturating_add(idx_u32.saturating_mul(row_height));
        let metric = if any_cost {
            item.usage.cost.total_micro_usd
        } else {
            item.usage.total_tokens
        };
        let bar_w = scale_u128_to_u32(metric, max_metric, bar_max_width).max(2);
        let raw_name = format!("{}/{}", item.provider.as_str(), item.model.as_str());
        let redacted_name = redact_secrets(&raw_name);
        let safe_name = escape_html(&truncate_chars(&redacted_name, 30));
        let full_safe_name = escape_html(&redacted_name);
        let value_label = if any_cost {
            format_micro_usd(item.usage.cost.total_micro_usd, 4)
        } else {
            format!("{} tok", format_compact_u128(item.usage.total_tokens))
        };

        let text_y = row_y.saturating_add(17);
        let bar_x = label_width.saturating_add(8);
        let val_x = width.saturating_sub(10);

        push_fmt(
            &mut svg,
            format_args!(
                "<text class=\"row-label\" x=\"{label_width}\" y=\"{text_y}\" text-anchor=\"end\">{safe_name}</text>\
                 <rect class=\"share-track\" x=\"{bar_x}\" y=\"{}\" width=\"{bar_max_width}\" height=\"16\" rx=\"3\"/>\
                 <rect class=\"share-bar\" x=\"{bar_x}\" y=\"{}\" width=\"{bar_w}\" height=\"16\" rx=\"3\">\
                 <title>{full_safe_name}: {value_label} ({} turns, {} tokens)</title></rect>\
                 <text class=\"row-value\" x=\"{val_x}\" y=\"{text_y}\" text-anchor=\"end\">{value_label}</text>",
                row_y.saturating_add(4),
                row_y.saturating_add(4),
                item.usage.turn_count,
                item.usage.total_tokens,
            ),
        );
    }

    svg.push_str("</svg>");
    svg
}

/// Stream an inline SVG trace waterfall diagram directly into `out`, enforcing `max_bytes`
/// incrementally before and after each track, marker, and span (`CS-37`).
pub(crate) fn write_trace_waterfall_svg_bounded(
    out: &mut String,
    waterfall: &TraceWaterfall,
    max_bytes: usize,
) -> Result<(), StatsError> {
    check_html_byte_limit(out.len(), max_bytes)?;

    let total_rows: usize = waterfall
        .tracks
        .iter()
        .map(|track| 1_usize.saturating_add(track.spans.len()))
        .sum();
    if total_rows == 0 {
        out.push_str("<p class=\"empty\">Trace contains no spans.</p>");
        return check_html_byte_limit(out.len(), max_bytes);
    }

    let width: u32 = 960;
    let label_width: u32 = 260;
    let right_pad: u32 = 110;
    let timeline_x = label_width.saturating_add(12);
    let timeline_width = width
        .saturating_sub(timeline_x)
        .saturating_sub(right_pad)
        .max(120);
    let header_height: u32 = 28;
    let row_height: u32 = 24;
    let height = header_height
        .saturating_add(
            u32::try_from(total_rows)
                .unwrap_or(1)
                .saturating_mul(row_height),
        )
        .saturating_add(16);

    let wall_ms = waterfall.summary.wall_ms;
    let start_ms = waterfall.started_at_unix_ms;

    push_fmt(
        out,
        format_args!(
            "<svg class=\"waterfall-svg\" viewBox=\"0 0 {width} {height}\" role=\"img\" aria-label=\"Trace waterfall for {}\">",
            escape_redacted_html(&waterfall.session_id.to_string()),
        ),
    );

    // Vertical timeline guide ticks at 0%, 25%, 50%, 75%, 100%.
    for step in 0_u32..=4 {
        let tick_x = timeline_x.saturating_add((timeline_width.saturating_mul(step)) / 4);
        let tick_ms = (u128::from(wall_ms).saturating_mul(u128::from(step))) / 4;
        push_fmt(
            out,
            format_args!(
                "<line class=\"grid-line\" x1=\"{tick_x}\" y1=\"{header_height}\" x2=\"{tick_x}\" y2=\"{}\"/>\
                 <text class=\"axis-label\" x=\"{tick_x}\" y=\"18\" text-anchor=\"middle\">{tick_ms}ms</text>",
                height.saturating_sub(8),
            ),
        );
    }
    check_html_byte_limit(out.len(), max_bytes)?;

    let mut row_idx: u32 = 0;
    for track in &waterfall.tracks {
        check_html_byte_limit(out.len(), max_bytes)?;
        let track_y = header_height.saturating_add(row_idx.saturating_mul(row_height));
        let indent_px = u32::try_from(track.depth.min(6))
            .unwrap_or(0)
            .saturating_mul(12);
        let safe_track = escape_redacted_truncated_html(&track.label, 30);
        push_fmt(
            out,
            format_args!(
                "<rect class=\"track-bg\" x=\"0\" y=\"{track_y}\" width=\"{width}\" height=\"{row_height}\"/>\
                 <text class=\"track-label\" x=\"{}\" y=\"{}\">{safe_track}</text>",
                8_u32.saturating_add(indent_px),
                track_y.saturating_add(16),
            ),
        );
        check_html_byte_limit(out.len(), max_bytes)?;

        for marker in &track.markers {
            check_html_byte_limit(out.len(), max_bytes)?;
            let rel = marker.time_unix_ms.saturating_sub(start_ms);
            let mx = timeline_x.saturating_add(scale_u128_to_u32(
                u128::from(rel),
                u128::from(wall_ms.max(1)),
                timeline_width,
            ));
            let my = track_y.saturating_add(12);
            let safe_marker = escape_redacted_html(&marker.label);
            push_fmt(
                out,
                format_args!(
                    "<circle class=\"trace-marker\" cx=\"{mx}\" cy=\"{my}\" r=\"4\">\
                     <title>[{}] {safe_marker} (+{rel}ms)</title></circle>",
                    marker.kind.as_str(),
                ),
            );
            check_html_byte_limit(out.len(), max_bytes)?;
        }

        row_idx = row_idx.saturating_add(1);

        for span in &track.spans {
            check_html_byte_limit(out.len(), max_bytes)?;
            let span_y = header_height.saturating_add(row_idx.saturating_mul(row_height));
            let span_indent = u32::try_from(track.depth.saturating_add(span.depth).min(6))
                .unwrap_or(0)
                .saturating_mul(10);
            let crit_prefix = if span.on_critical_path { "* " } else { "" };
            let raw_row_label = format!("{crit_prefix}[{}] {}", span.kind.short_tag(), span.label);
            let safe_label = escape_redacted_truncated_html(&raw_row_label, 30);

            let rel_start = span.start_unix_ms.saturating_sub(start_ms);
            let rel_end = span.end_unix_ms.saturating_sub(start_ms);
            let denom = u128::from(wall_ms.max(1));
            let bar_offset = scale_u128_to_u32(u128::from(rel_start), denom, timeline_width);
            let bar_end = scale_u128_to_u32(u128::from(rel_end), denom, timeline_width);
            let bar_x = timeline_x.saturating_add(bar_offset);
            let bar_w = bar_end.saturating_sub(bar_offset).max(3);

            let mut css_classes = format!("span-bar kind-{}", span.kind.css_class());
            if span.on_critical_path {
                css_classes.push_str(" critical");
            }
            if span.is_error {
                css_classes.push_str(" error");
            }

            let tooltip = build_span_tooltip(span);
            let dur_label = format!("{}ms", span.duration_ms);
            let dur_x = width.saturating_sub(8);

            push_fmt(
                out,
                format_args!(
                    "<text class=\"span-label\" x=\"{}\" y=\"{}\">{safe_label}</text>\
                     <rect class=\"{css_classes}\" x=\"{bar_x}\" y=\"{}\" width=\"{bar_w}\" height=\"16\" rx=\"3\">\
                     <title>{tooltip}</title></rect>",
                    14_u32.saturating_add(span_indent),
                    span_y.saturating_add(16),
                    span_y.saturating_add(4),
                ),
            );

            if span.kind == TraceSpanKind::Model {
                if let Some(ttft) = span.ttft_ms {
                    if span.duration_ms > 0 && ttft > 0 {
                        let ttft_w = scale_u128_to_u32(
                            u128::from(ttft),
                            u128::from(span.duration_ms),
                            bar_w,
                        )
                        .min(bar_w);
                        if ttft_w > 0 {
                            push_fmt(
                                out,
                                format_args!(
                                    "<rect class=\"ttft-overlay\" x=\"{bar_x}\" y=\"{}\" width=\"{ttft_w}\" height=\"16\" rx=\"3\"/>",
                                    span_y.saturating_add(4),
                                ),
                            );
                        }
                    }
                }
            }

            push_fmt(
                out,
                format_args!(
                    "<text class=\"row-value\" x=\"{dur_x}\" y=\"{}\" text-anchor=\"end\">{dur_label}</text>",
                    span_y.saturating_add(16),
                ),
            );
            check_html_byte_limit(out.len(), max_bytes)?;

            row_idx = row_idx.saturating_add(1);
        }
    }

    out.push_str("</svg>");
    check_html_byte_limit(out.len(), max_bytes)
}

fn build_span_tooltip(span: &crate::trace::TraceSpan) -> String {
    let mut parts = vec![format!(
        "[{}] {} ({}ms)",
        span.kind.short_tag(),
        escape_redacted_html(&span.label),
        span.duration_ms
    )];
    if span.on_critical_path {
        parts.push("CRITICAL PATH".to_owned());
    }
    if span.is_error {
        parts.push("ERROR".to_owned());
    }
    if let Some(ttft) = span.ttft_ms {
        parts.push(format!("TTFT {ttft}ms"));
    }
    if let Some(tokens) = span.tokens {
        parts.push(format!("{tokens} tokens"));
    }
    if let Some(cost) = span.cost_micro_usd {
        parts.push(format_micro_usd(cost, 6));
    }
    if let Some(detail) = &span.detail {
        parts.push(escape_redacted_html(detail));
    }
    parts.join(" · ")
}

fn scale_u128_to_u32(value: u128, max_value: u128, range: u32) -> u32 {
    if value == 0 || max_value == 0 || range == 0 {
        return 0;
    }
    let scaled = value
        .saturating_mul(u128::from(range))
        .saturating_add(max_value / 2)
        / max_value;
    u32::try_from(scaled.min(u128::from(range))).unwrap_or(range)
}

fn format_compact_u128(value: u128) -> String {
    if value >= 1_000_000 {
        let tenths = value.saturating_mul(10) / 1_000_000;
        format!("{}.{}M", tenths / 10, tenths % 10)
    } else if value >= 1_000 {
        let tenths = value.saturating_mul(10) / 1_000;
        format!("{}.{}k", tenths / 10, tenths % 10)
    } else {
        value.to_string()
    }
}

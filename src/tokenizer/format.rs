//! Terminal table formatting for [`crate::ToksReport`] (`oms toks`).

use oms_sdk::sanitize_terminal_text;

use crate::{
    aiu::format_micro_usd,
    redact::redact_secrets,
    tokenizer::{TokenCostEstimate, TokenEncoding, TokenSource, ToksReport},
};

fn sanitize_and_redact(text: &str) -> String {
    redact_secrets(&sanitize_terminal_text(text))
}

/// Render a compact, terminal-safe ASCII table matching `oms toks` output.
pub fn format_toks_table(report: &ToksReport) -> String {
    let source_label = match &report.source {
        TokenSource::Text => "text".to_owned(),
        TokenSource::Stdin => "stdin".to_owned(),
        TokenSource::File { label } => sanitize_and_redact(label),
    };

    let baseline = report
        .encodings
        .iter()
        .find(|row| row.encoding == TokenEncoding::O200kBase)
        .map_or(0, |row| row.tokens);

    let safe_rows: Vec<(String, String, TokenEncoding, u64)> = report
        .encodings
        .iter()
        .map(|row| {
            (
                sanitize_and_redact(&row.name),
                sanitize_and_redact(&row.model_families),
                row.encoding,
                row.tokens,
            )
        })
        .collect();

    let models_width = safe_rows
        .iter()
        .map(|(_, families, _, _)| families.len())
        .max()
        .unwrap_or(10)
        .saturating_add(2);

    let mut lines = Vec::with_capacity(safe_rows.len().saturating_add(6));
    lines.push(format!("input  {source_label}"));
    lines.push(format!(
        "size   {} · {} chars · {} lines",
        format_bytes_human(report.bytes),
        report.chars,
        report.lines,
    ));
    lines.push(String::new());
    lines.push(format!(
        "{:<16}{:<models_width$}{:>10}{:>11}{:>10}",
        "encoding", "models", "tokens", "chars/tok", "vs o200k",
    ));

    for (name, families, encoding, tokens) in safe_rows {
        let ratio = if tokens > 0 {
            let scaled = u128::from(report.chars)
                .saturating_mul(100)
                .saturating_add(u128::from(tokens) / 2)
                / u128::from(tokens);
            let whole = scaled / 100;
            let frac = scaled % 100;
            format!("{whole}.{frac:02}")
        } else {
            "-".to_owned()
        };

        let delta = if encoding == TokenEncoding::O200kBase || baseline == 0 {
            "-".to_owned()
        } else {
            format_delta_percent(tokens, baseline)
        };

        lines.push(format!(
            "{name:<16}{families:<models_width$}{tokens:>10}{ratio:>11}{delta:>10}",
        ));
    }

    lines.join("\n")
}

/// Format a compact single-line summary for a [`TokenCostEstimate`].
pub fn format_cost_estimate_line(estimate: &TokenCostEstimate) -> String {
    let provider = sanitize_and_redact(&estimate.provider);
    let model = sanitize_and_redact(&estimate.model_id);
    let ctx_part = match (
        estimate.context_window_tokens,
        estimate.context_utilization_bps,
    ) {
        (Some(window), Some(bps)) => {
            let pct = f64::from(bps) / 100.0;
            format!(" ({pct:.2}% of {window} ctx)")
        }
        _ => String::new(),
    };
    format!(
        "{provider}/{model} [{}]: {} in / {} out -> {}{ctx_part}",
        estimate.encoding.name(),
        estimate.input_tokens,
        estimate.output_tokens,
        format_micro_usd(estimate.cost.total_micro_usd, 6),
    )
}

fn format_delta_percent(tokens: u64, baseline: u64) -> String {
    if tokens >= baseline {
        let diff = u128::from(tokens.saturating_sub(baseline));
        let tenths = diff
            .saturating_mul(1_000)
            .saturating_add(u128::from(baseline) / 2)
            / u128::from(baseline);
        let whole = tenths / 10;
        let frac = tenths % 10;
        format!("+{whole}.{frac}%")
    } else {
        let diff = u128::from(baseline.saturating_sub(tokens));
        let tenths = diff
            .saturating_mul(1_000)
            .saturating_add(u128::from(baseline) / 2)
            / u128::from(baseline);
        let whole = tenths / 10;
        let frac = tenths % 10;
        format!("-{whole}.{frac}%")
    }
}

fn format_bytes_human(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes < KIB {
        format!("{bytes} B")
    } else if bytes < MIB {
        let tenths = u128::from(bytes)
            .saturating_mul(10)
            .saturating_add(u128::from(KIB) / 2)
            / u128::from(KIB);
        format!("{}.{} KiB", tenths / 10, tenths % 10)
    } else {
        let tenths = u128::from(bytes)
            .saturating_mul(10)
            .saturating_add(u128::from(MIB) / 2)
            / u128::from(MIB);
        format!("{}.{} MiB", tenths / 10, tenths % 10)
    }
}

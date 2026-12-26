//! Exact checked integer AIU (AI Credit Units) accounting and cross-provider normalization
//! (`CS-36`).
//!
//! One AIU equals `1_000_000_000` (`10^9`) `nano-AIU`, matching the `oh-my-soup` billing-frame
//! scale (`NANO_AIU_PER_CREDIT = 1e9`). Both server-reported AIU credits (such as GitHub Copilot
//! billing frames, including lower-bound tracking for calls missing a billing frame) and
//! cross-provider USD/token-normalized AIU units are computed with checked `u128` arithmetic.

use std::fmt;

use oms_contracts::TokenUsage;
use serde::{Deserialize, Serialize};

use crate::error::StatsError;

/// Number of `nano-AIU` in one whole AIU credit (`10^9`).
pub const NANO_AIU_PER_AIU: u128 = 1_000_000_000;

/// Default USD value of one normalized AIU in `micro-USD` (`$0.01 = 10_000 micro-USD` ->
/// `$1.00 = 100.0 AIU`).
pub const DEFAULT_MICRO_USD_PER_AIU: u64 = 10_000;

/// Token pricing denominator (`1_000_000` tokens = `1 MTok`).
const TOKENS_PER_MILLION: u128 = 1_000_000;

/// Server-reported AIU telemetry attached to a single model turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AiuReport {
    /// Provider does not emit server-side AIU billing frames for this call.
    #[default]
    NotApplicable,
    /// Provider explicitly reported a charge in `nano-AIU` (`10^9` = 1.0 AIU).
    Reported {
        /// Exact server-reported `nano-AIU`.
        nano_aiu: u64,
    },
    /// Provider expects a billing frame for this model, but the frame never arrived.
    /// Aggregates treat the reported sum as a lower bound (`+`).
    MissingBillingFrame,
}

/// Configurable cross-provider normalization policy mapping USD or raw tokens to `nano-AIU`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiuNormalizationPolicy {
    /// How many `micro-USD` correspond to `1.0 AIU` (`10^9 nano-AIU`). Must be `> 0`.
    pub micro_usd_per_aiu: u64,
    /// Fallback `nano-AIU` per `1,000,000` uncached input tokens when a turn is unpriced.
    pub fallback_input_nano_aiu_per_mtok: u64,
    /// Fallback `nano-AIU` per `1,000,000` output tokens when a turn is unpriced.
    pub fallback_output_nano_aiu_per_mtok: u64,
    /// Fallback `nano-AIU` per `1,000,000` cached input read tokens when a turn is unpriced.
    pub fallback_cache_read_nano_aiu_per_mtok: u64,
    /// Fallback `nano-AIU` per `1,000,000` cache write tokens when a turn is unpriced.
    pub fallback_cache_write_nano_aiu_per_mtok: u64,
    /// Fallback `nano-AIU` per `1,000,000` reasoning tokens when a turn is unpriced.
    pub fallback_reasoning_nano_aiu_per_mtok: u64,
}

impl Default for AiuNormalizationPolicy {
    fn default() -> Self {
        Self {
            // $0.01 == 1.0 AIU -> $1.00 == 100.0 AIU
            micro_usd_per_aiu: DEFAULT_MICRO_USD_PER_AIU,
            // Fallback weights anchored to a $1/MTok input, $4/MTok output reference curve:
            // $1.00 / MTok = 100 AIU / MTok = 100_000_000_000 nano-AIU / MTok.
            fallback_input_nano_aiu_per_mtok: 100_000_000_000,
            fallback_output_nano_aiu_per_mtok: 400_000_000_000,
            fallback_cache_read_nano_aiu_per_mtok: 10_000_000_000,
            fallback_cache_write_nano_aiu_per_mtok: 125_000_000_000,
            fallback_reasoning_nano_aiu_per_mtok: 200_000_000_000,
        }
    }
}

impl AiuNormalizationPolicy {
    /// Validate policy invariants fail-closed.
    pub fn validate(&self) -> Result<(), StatsError> {
        if self.micro_usd_per_aiu == 0 {
            return Err(StatsError::invalid_input(
                "micro_usd_per_aiu",
                "must be greater than 0",
            ));
        }
        Ok(())
    }

    /// Convert an exact `micro-USD` amount into normalized `nano-AIU` using checked `u128`
    /// round-half-up arithmetic (`CS-36`).
    pub fn micro_usd_to_nano_aiu(&self, micro_usd: u128) -> Result<u128, StatsError> {
        self.validate()?;
        if micro_usd == 0 {
            return Ok(0);
        }
        let denom = u128::from(self.micro_usd_per_aiu);
        let numerator =
            micro_usd
                .checked_mul(NANO_AIU_PER_AIU)
                .ok_or(StatsError::NumericOverflow {
                    context: "micro_usd_to_nano_aiu multiplication",
                })?;
        let rounded = numerator
            .checked_add(denom / 2)
            .ok_or(StatsError::NumericOverflow {
                context: "micro_usd_to_nano_aiu rounding",
            })?;
        Ok(rounded / denom)
    }

    /// Estimate normalized `nano-AIU` from token counts for unpriced/subscription-only models.
    pub fn tokens_to_nano_aiu(
        &self,
        usage: TokenUsage,
        cache_write_tokens: u64,
    ) -> Result<u128, StatsError> {
        self.validate()?;
        let cached_reads = usage.cached_input_tokens.min(usage.input_tokens);
        let uncached_input = usage.input_tokens.saturating_sub(cached_reads);

        let input_part =
            scaled_token_nano_aiu(uncached_input, self.fallback_input_nano_aiu_per_mtok)?;
        let output_part =
            scaled_token_nano_aiu(usage.output_tokens, self.fallback_output_nano_aiu_per_mtok)?;
        let cache_read_part =
            scaled_token_nano_aiu(cached_reads, self.fallback_cache_read_nano_aiu_per_mtok)?;
        let cache_write_part = scaled_token_nano_aiu(
            cache_write_tokens,
            self.fallback_cache_write_nano_aiu_per_mtok,
        )?;
        let reasoning_part = scaled_token_nano_aiu(
            usage.reasoning_tokens,
            self.fallback_reasoning_nano_aiu_per_mtok,
        )?;

        input_part
            .checked_add(output_part)
            .and_then(|acc| acc.checked_add(cache_read_part))
            .and_then(|acc| acc.checked_add(cache_write_part))
            .and_then(|acc| acc.checked_add(reasoning_part))
            .ok_or(StatsError::NumericOverflow {
                context: "tokens_to_nano_aiu sum",
            })
    }

    /// Compute the canonical normalized `nano-AIU` for a single turn:
    /// 1. If the server reported `AiuReport::Reported { nano_aiu }`, preserve it verbatim.
    /// 2. Otherwise, if `total_micro_usd > 0`, convert exact USD cost via [`Self::micro_usd_to_nano_aiu`].
    /// 3. Otherwise, if `cost_unpriced` is true, fall back to token-weighted normalization via
    ///    [`Self::tokens_to_nano_aiu`].
    /// 4. Otherwise (genuinely free local model with `$0` cost), return `0`.
    pub fn normalize_turn(
        &self,
        report: AiuReport,
        total_micro_usd: u128,
        cost_unpriced: bool,
        usage: TokenUsage,
        cache_write_tokens: u64,
    ) -> Result<u128, StatsError> {
        self.validate()?;
        if let AiuReport::Reported { nano_aiu } = report {
            return Ok(u128::from(nano_aiu));
        }
        if total_micro_usd > 0 {
            return self.micro_usd_to_nano_aiu(total_micro_usd);
        }
        if cost_unpriced {
            return self.tokens_to_nano_aiu(usage, cache_write_tokens);
        }
        Ok(0)
    }
}

fn scaled_token_nano_aiu(tokens: u64, rate_per_mtok: u64) -> Result<u128, StatsError> {
    if tokens == 0 || rate_per_mtok == 0 {
        return Ok(0);
    }
    let numerator = u128::from(tokens)
        .checked_mul(u128::from(rate_per_mtok))
        .ok_or(StatsError::NumericOverflow {
            context: "scaled_token_nano_aiu multiplication",
        })?;
    let rounded =
        numerator
            .checked_add(TOKENS_PER_MILLION / 2)
            .ok_or(StatsError::NumericOverflow {
                context: "scaled_token_nano_aiu rounding",
            })?;
    Ok(rounded / TOKENS_PER_MILLION)
}

/// Aggregated AIU summary combining server-reported billing credits and normalized cross-provider
/// AIU totals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiuSummary {
    /// Sum of server-reported `nano-AIU` across turns that emitted billing frames.
    pub reported_nano_aiu: u128,
    /// Number of turns that explicitly reported a server billing frame.
    pub reported_turns: u64,
    /// Number of turns that expected a billing frame which never arrived. When `> 0`,
    /// [`Self::reported_nano_aiu`] is a lower bound.
    pub missing_billing_frame_turns: u64,
    /// Unified cross-provider normalized `nano-AIU` total across all turns.
    pub normalized_nano_aiu: u128,
}

impl AiuSummary {
    /// Returns `true` if any turn reported a server billing frame or missed one.
    pub const fn has_reported_credits(&self) -> bool {
        self.reported_turns > 0 || self.missing_billing_frame_turns > 0
    }

    /// Format [`Self::reported_nano_aiu`] to `decimals` (clamped `0..=9`) decimal places,
    /// appending `+` when [`Self::missing_billing_frame_turns`] is positive, or `"-"` when no
    /// server-reported credits exist.
    pub fn format_reported(&self, decimals: u8) -> String {
        if !self.has_reported_credits() {
            return "-".to_owned();
        }
        let mut formatted = format_nano_aiu(self.reported_nano_aiu, decimals);
        if self.missing_billing_frame_turns > 0 {
            formatted.push('+');
        }
        formatted
    }

    /// Format [`Self::normalized_nano_aiu`] to `decimals` (clamped `0..=9`) decimal places.
    pub fn format_normalized(&self, decimals: u8) -> String {
        format_nano_aiu(self.normalized_nano_aiu, decimals)
    }

    /// Checked accumulation of two [`AiuSummary`] totals (`CS-36`).
    pub fn checked_add(self, other: Self) -> Result<Self, StatsError> {
        let reported_nano_aiu = self
            .reported_nano_aiu
            .checked_add(other.reported_nano_aiu)
            .ok_or(StatsError::NumericOverflow {
                context: "AiuSummary::reported_nano_aiu",
            })?;
        let reported_turns = self
            .reported_turns
            .checked_add(other.reported_turns)
            .ok_or(StatsError::NumericOverflow {
                context: "AiuSummary::reported_turns",
            })?;
        let missing_billing_frame_turns = self
            .missing_billing_frame_turns
            .checked_add(other.missing_billing_frame_turns)
            .ok_or(StatsError::NumericOverflow {
                context: "AiuSummary::missing_billing_frame_turns",
            })?;
        let normalized_nano_aiu = self
            .normalized_nano_aiu
            .checked_add(other.normalized_nano_aiu)
            .ok_or(StatsError::NumericOverflow {
                context: "AiuSummary::normalized_nano_aiu",
            })?;
        Ok(Self {
            reported_nano_aiu,
            reported_turns,
            missing_billing_frame_turns,
            normalized_nano_aiu,
        })
    }
}

impl fmt::Display for AiuSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} AIU", self.format_normalized(4))
    }
}

/// Format an exact `nano-AIU` integer with `decimals` fractional digits (`0..=9`) using exact
/// integer round-half-up arithmetic (zero floating-point drift).
pub fn format_nano_aiu(nano_aiu: u128, decimals: u8) -> String {
    let clamped = decimals.min(9);
    let shift = 9_u32.saturating_sub(u32::from(clamped));
    let divisor = 10_u128.pow(shift);
    let rounded = nano_aiu.saturating_add(divisor / 2) / divisor;
    if clamped == 0 {
        return rounded.to_string();
    }
    let scale = 10_u128.pow(u32::from(clamped));
    let whole = rounded / scale;
    let frac = rounded % scale;
    let width = usize::from(clamped);
    format!("{whole}.{frac:0width$}")
}

/// Format an exact `micro-USD` integer as `$<dollars>.<micros>` (or 4 decimals when `decimals`
/// is specified, clamped `0..=6`).
pub fn format_micro_usd(micro_usd: u128, decimals: u8) -> String {
    let clamped = decimals.min(6);
    let shift = 6_u32.saturating_sub(u32::from(clamped));
    let divisor = 10_u128.pow(shift);
    let rounded = micro_usd.saturating_add(divisor / 2) / divisor;
    if clamped == 0 {
        return format!("${rounded}");
    }
    let scale = 10_u128.pow(u32::from(clamped));
    let whole = rounded / scale;
    let frac = rounded % scale;
    let width = usize::from(clamped);
    format!("${whole}.{frac:0width$}")
}

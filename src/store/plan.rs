//! Hybrid rollup query partitioning and checked basis-point math shared by store queries.

use crate::{
    error::StatsError,
    store::{
        calendar::{ceil_hour_ms, floor_hour_ms},
        types::{BASIS_POINTS_DENOM, StatsFilter, TimeRange},
    },
};

/// Upper bound on sessions returned by a single listing query (`CS-37`).
pub(crate) const MAX_SESSION_LIST_LIMIT: usize = 5_000;

/// Maximum rows folded in one summary table breakdown (`CS-37`).
pub(crate) const MAX_BREAKDOWN_GROUPS: usize = 10_000;

/// Partition of a [`StatsFilter`] into disjoint materialized hourly rollup scans and optional
/// sub-hour boundary raw scans so range queries are both fast and millisecond-exact.
pub(crate) enum QueryPlan {
    RollupsOnly {
        bucket_min: Option<u64>,
        bucket_max_excl: Option<u64>,
    },
    RawOnly {
        start_incl: Option<u64>,
        end_incl: Option<u64>,
    },
    Hybrid {
        rollup_min: u64,
        rollup_max_excl: Option<u64>,
        left_raw: Option<(u64, u64)>,
        right_raw: Option<(u64, u64)>,
    },
}

impl QueryPlan {
    pub(crate) fn for_filter(filter: &StatsFilter) -> Result<Self, StatsError> {
        Self::plan(filter, filter.session_id.is_some())
    }

    /// Build a query plan for tool-call queries (`hourly_tool_rollups` is not partitioned by
    /// `session_id` or `agent_role`, so filters on either fall back to exact raw `tool_calls`
    /// scans).
    pub(crate) fn for_tool_filter(filter: &StatsFilter) -> Result<Self, StatsError> {
        Self::plan(
            filter,
            filter.session_id.is_some() || filter.agent_role.is_some(),
        )
    }

    fn plan(filter: &StatsFilter, force_raw: bool) -> Result<Self, StatsError> {
        filter.time_range.validate()?;
        if force_raw {
            let (start_incl, end_incl) = match filter.time_range {
                TimeRange::All => (None, None),
                TimeRange::Since { start_unix_ms } => (Some(start_unix_ms), None),
                TimeRange::Between {
                    start_unix_ms,
                    end_unix_ms,
                } => (Some(start_unix_ms), Some(end_unix_ms)),
            };
            return Ok(Self::RawOnly {
                start_incl,
                end_incl,
            });
        }

        match filter.time_range {
            TimeRange::All => Ok(Self::RollupsOnly {
                bucket_min: None,
                bucket_max_excl: None,
            }),
            TimeRange::Since { start_unix_ms } => {
                let Some(aligned) = ceil_hour_ms(start_unix_ms)
                    .filter(|candidate| i64::try_from(*candidate).is_ok())
                else {
                    return Ok(Self::RawOnly {
                        start_incl: Some(start_unix_ms),
                        end_incl: None,
                    });
                };
                if aligned == start_unix_ms {
                    Ok(Self::RollupsOnly {
                        bucket_min: Some(aligned),
                        bucket_max_excl: None,
                    })
                } else {
                    Ok(Self::Hybrid {
                        rollup_min: aligned,
                        rollup_max_excl: None,
                        left_raw: Some((start_unix_ms, aligned.saturating_sub(1))),
                        right_raw: None,
                    })
                }
            }
            TimeRange::Between {
                start_unix_ms,
                end_unix_ms,
            } => {
                let left_aligned = ceil_hour_ms(start_unix_ms);
                let full_end_excl = end_unix_ms
                    .checked_add(1)
                    .map_or_else(|| floor_hour_ms(end_unix_ms), floor_hour_ms);

                if let Some(full_start) = left_aligned {
                    if full_start < full_end_excl {
                        let left_raw = if start_unix_ms < full_start {
                            Some((start_unix_ms, full_start.saturating_sub(1)))
                        } else {
                            None
                        };
                        let right_raw = if full_end_excl <= end_unix_ms {
                            Some((full_end_excl, end_unix_ms))
                        } else {
                            None
                        };
                        if left_raw.is_none() && right_raw.is_none() {
                            return Ok(Self::RollupsOnly {
                                bucket_min: Some(full_start),
                                bucket_max_excl: Some(full_end_excl),
                            });
                        }
                        return Ok(Self::Hybrid {
                            rollup_min: full_start,
                            rollup_max_excl: Some(full_end_excl),
                            left_raw,
                            right_raw,
                        });
                    }
                }
                Ok(Self::RawOnly {
                    start_incl: Some(start_unix_ms),
                    end_incl: Some(end_unix_ms),
                })
            }
        }
    }
}

/// Compute `round_half_up(numerator * 10_000 / denominator)` clamped to `0..=10_000`.
pub(crate) fn ratio_bps(numerator: u128, denominator: u128) -> u32 {
    if denominator == 0 || numerator == 0 {
        return 0;
    }
    let scaled = numerator
        .saturating_mul(u128::from(BASIS_POINTS_DENOM))
        .saturating_add(denominator / 2)
        / denominator;
    u32::try_from(scaled.min(u128::from(BASIS_POINTS_DENOM))).unwrap_or(BASIS_POINTS_DENOM)
}

/// Compute signed prompt cache cost savings in basis points (`(uncached - actual) / uncached`).
pub(crate) fn signed_savings_bps(uncached_cost: u128, actual_cost: u128) -> i32 {
    if uncached_cost == 0 {
        return 0;
    }
    let scale = u128::from(BASIS_POINTS_DENOM);
    let max_i32 = u128::try_from(i32::MAX).unwrap_or(0);
    if uncached_cost >= actual_cost {
        let diff = uncached_cost - actual_cost;
        let bps = diff.saturating_mul(scale).saturating_add(uncached_cost / 2) / uncached_cost;
        i32::try_from(bps.min(max_i32)).unwrap_or(i32::MAX)
    } else {
        let diff = actual_cost - uncached_cost;
        let bps = diff.saturating_mul(scale).saturating_add(uncached_cost / 2) / uncached_cost;
        let clamped = i32::try_from(bps.min(max_i32)).unwrap_or(i32::MAX);
        -clamped
    }
}

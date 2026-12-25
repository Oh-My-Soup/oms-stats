//! Pure-Rust checked `UTC` civil calendar and time-bucket arithmetic (`CS-36`).
//!
//! Uses Howard Hinnant's exact civil-from-days / days-from-civil formulas so hourly, daily,
//! Monday-aligned ISO weekly, and calendar-monthly rollups require zero external date crates.

use crate::store::types::TimeGranularity;

/// Milliseconds in one hour (`3_600_000`).
pub(crate) const HOUR_MS: u64 = 3_600_000;

/// Milliseconds in one `UTC` day (`86_400_000`).
pub(crate) const DAY_MS: u64 = 86_400_000;

/// Align `timestamp_unix_ms` down to its enclosing `UTC` hour start.
pub(crate) const fn floor_hour_ms(timestamp_unix_ms: u64) -> u64 {
    (timestamp_unix_ms / HOUR_MS) * HOUR_MS
}

/// Align `timestamp_unix_ms` up to the next `UTC` hour boundary (or return unchanged if already
/// aligned). Returns `None` on overflow.
pub(crate) fn ceil_hour_ms(timestamp_unix_ms: u64) -> Option<u64> {
    let rem = timestamp_unix_ms % HOUR_MS;
    if rem == 0 {
        Some(timestamp_unix_ms)
    } else {
        timestamp_unix_ms.checked_add(HOUR_MS - rem)
    }
}

/// Compute the bucket start timestamp (in `UTC` Unix milliseconds) and canonical label for
/// `timestamp_unix_ms` under `granularity`.
pub(crate) fn bucket_for_timestamp(
    timestamp_unix_ms: u64,
    granularity: TimeGranularity,
) -> (u64, String) {
    match granularity {
        TimeGranularity::Hourly => {
            let start = floor_hour_ms(timestamp_unix_ms);
            let days = start / DAY_MS;
            let hour = (start % DAY_MS) / HOUR_MS;
            let (year, month, day) = civil_from_unix_days(days);
            (
                start,
                format!("{year:04}-{month:02}-{day:02} {hour:02}:00Z"),
            )
        }
        TimeGranularity::Daily => {
            let days = timestamp_unix_ms / DAY_MS;
            let start = days.saturating_mul(DAY_MS);
            let (year, month, day) = civil_from_unix_days(days);
            (start, format!("{year:04}-{month:02}-{day:02}"))
        }
        TimeGranularity::Weekly => {
            // 1970-01-01 was a Thursday (weekday index 3 where Monday = 0, Sunday = 6).
            let days = timestamp_unix_ms / DAY_MS;
            let days_since_monday = (days.saturating_add(3)) % 7;
            let monday_days = days.saturating_sub(days_since_monday);
            let start = monday_days.saturating_mul(DAY_MS);
            let (year, month, day) = civil_from_unix_days(monday_days);
            (start, format!("{year:04}-{month:02}-{day:02}"))
        }
        TimeGranularity::Monthly => {
            let days = timestamp_unix_ms / DAY_MS;
            let (year, month, _day) = civil_from_unix_days(days);
            let first_day = unix_days_from_civil(year, month, 1);
            let start = first_day.saturating_mul(DAY_MS);
            (start, format!("{year:04}-{month:02}"))
        }
    }
}

/// Format a `UTC` Unix millisecond timestamp as `YYYY-MM-DD HH:MM:SSZ`.
pub(crate) fn format_utc_timestamp(timestamp_unix_ms: u64) -> String {
    let days = timestamp_unix_ms / DAY_MS;
    let rem_ms = timestamp_unix_ms % DAY_MS;
    let total_secs = rem_ms / 1_000;
    let hours = total_secs / 3_600;
    let minutes = (total_secs % 3_600) / 60;
    let seconds = total_secs % 60;
    let (year, month, day) = civil_from_unix_days(days);
    format!("{year:04}-{month:02}-{day:02} {hours:02}:{minutes:02}:{seconds:02}Z")
}

/// Convert non-negative Unix days since `1970-01-01` to `(year, month, day)` in the proleptic
/// Gregorian calendar (Howard Hinnant algorithm).
pub(crate) fn civil_from_unix_days(unix_days: u64) -> (i64, u32, u32) {
    let z_days = i64::try_from(unix_days)
        .unwrap_or(i64::MAX / 2)
        .saturating_add(719_468);
    let era = z_days.div_euclid(146_097);
    let doe = z_days.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let base_year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day_i64 = doy - (153 * mp + 2) / 5 + 1;
    let month_i64 = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month_i64 <= 2 {
        base_year + 1
    } else {
        base_year
    };
    let month = u32::try_from(month_i64).unwrap_or(1);
    let day = u32::try_from(day_i64).unwrap_or(1);
    (year, month, day)
}

/// Convert `(year, month, day)` (`year >= 1970`) to non-negative Unix days since `1970-01-01`.
pub(crate) fn unix_days_from_civil(year: i64, month: u32, day: u32) -> u64 {
    let adj_year = if month <= 2 { year - 1 } else { year };
    let era = adj_year.div_euclid(400);
    let yoe = adj_year.rem_euclid(400);
    let month_i64 = i64::from(month);
    let day_i64 = i64::from(day);
    let adj_month = if month_i64 > 2 {
        month_i64 - 3
    } else {
        month_i64 + 9
    };
    let doy = (153 * adj_month + 2) / 5 + day_i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let unix_days = era * 146_097 + doe - 719_468;
    u64::try_from(unix_days).unwrap_or(0)
}

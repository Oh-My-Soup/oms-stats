//! Strictly validated, bounded domain identifiers for `oms-stats` (`CS-27`, `CS-37`, `CS-82`).
//!
//! All string identifiers reject empty values, NUL bytes, ASCII control characters, leading or
//! trailing whitespace, and lengths exceeding their explicit byte caps.

use std::fmt;

use oms_model_catalog::normalize_provider_id;
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::StatsError;

/// Maximum byte length of standard stats identifiers (`record_id`, `span_id`, `track_id`,
/// `model_key`, `provider_key`, `tool_name`).
pub const MAX_STATS_ID_BYTES: usize = 256;

/// Maximum byte length of a [`ProjectKey`] (canonical workspace path or project label).
pub const MAX_PROJECT_KEY_BYTES: usize = 512;

fn validate_bounded_id(
    raw: &str,
    field: &'static str,
    max_bytes: usize,
) -> Result<String, StatsError> {
    if raw.is_empty() {
        return Err(StatsError::invalid_input(field, "must not be empty"));
    }
    if raw.len() > max_bytes {
        return Err(StatsError::LimitExceeded {
            resource: field,
            observed: u64::try_from(raw.len()).unwrap_or(u64::MAX),
            max: u64::try_from(max_bytes).unwrap_or(u64::MAX),
        });
    }
    if raw.trim() != raw {
        return Err(StatsError::invalid_input(
            field,
            "must not have leading or trailing whitespace",
        ));
    }
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(StatsError::invalid_input(
            field,
            "must not contain NUL or ASCII control characters",
        ));
    }
    Ok(raw.to_owned())
}

macro_rules! define_stats_id {
    ($(#[$meta:meta])* $name:ident, $field:literal, $max_bytes:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            /// Validate and construct a bounded identifier.
            pub fn new(value: impl AsRef<str>) -> Result<Self, StatsError> {
                validate_bounded_id(value.as_ref(), $field, $max_bytes).map(Self)
            }

            /// Borrow the validated string slice.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let raw = String::deserialize(deserializer)?;
                Self::new(&raw).map_err(serde::de::Error::custom)
            }
        }
    };
}

define_stats_id!(
    /// Unique identifier for one recorded model turn within a session (used for idempotent upserts).
    StatsRecordId,
    "stats_record_id",
    MAX_STATS_ID_BYTES
);

define_stats_id!(
    /// Normalized project or workspace identifier (e.g. canonical repository path or project slug).
    ProjectKey,
    "project_key",
    MAX_PROJECT_KEY_BYTES
);

define_stats_id!(
    /// Model identifier within a provider (e.g. `"claude-sonnet-4-5"`, `"gpt-5"`).
    ModelKey,
    "model_key",
    MAX_STATS_ID_BYTES
);

define_stats_id!(
    /// Tool identifier recorded in tool-call rollups and trace spans (e.g. `"read"`, `"bash"`).
    ToolName,
    "tool_name",
    MAX_STATS_ID_BYTES
);

define_stats_id!(
    /// Unique identifier for a span inside a [`crate::TraceWaterfall`].
    SpanId,
    "span_id",
    MAX_STATS_ID_BYTES
);

define_stats_id!(
    /// Unique identifier for a track (main session or subagent lane) inside a [`crate::TraceWaterfall`].
    TrackId,
    "track_id",
    MAX_STATS_ID_BYTES
);

/// Canonicalized provider identifier (normalized through `oms_model_catalog::normalize_provider_id`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct ProviderKey(String);

impl ProviderKey {
    /// Validate and canonicalize a provider identifier (e.g. `"amazon-bedrock"` -> `"bedrock"`).
    pub fn new(value: impl AsRef<str>) -> Result<Self, StatsError> {
        let validated = validate_bounded_id(value.as_ref(), "provider_key", MAX_STATS_ID_BYTES)?;
        let normalized = normalize_provider_id(&validated);
        validate_bounded_id(&normalized, "provider_key", MAX_STATS_ID_BYTES).map(Self)
    }

    /// Borrow the canonical provider identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for ProviderKey {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ProviderKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ProviderKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(&raw).map_err(serde::de::Error::custom)
    }
}

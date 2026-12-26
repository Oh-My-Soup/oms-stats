//! Fail-closed, secret-redacted error types for `oms-stats` (`CS-34`, `CS-54`, `R19`).

use thiserror::Error;

use crate::redact::redact_secrets;

/// Unified error type returned by `oms-stats` storage, tokenizer, trace, dashboard, and preview
/// server operations.
///
/// Every user-facing string stored inside variants is passed through [`redact_secrets`] via the
/// constructors below so credentials never escape into `Display`, `Debug`, or logs.
#[derive(Debug, Error)]
pub enum StatsError {
    /// A typed identifier or structured input violated validation invariants.
    #[error("invalid {field}: {reason}")]
    InvalidInput {
        /// Logical field name.
        field: &'static str,
        /// Redacted validation diagnostic.
        reason: String,
    },

    /// An explicit safety or memory bound (`CS-37`) was exceeded.
    #[error("limit exceeded for {resource}: observed {observed}, max {max}")]
    LimitExceeded {
        /// Name of the bounded resource.
        resource: &'static str,
        /// Observed size or count.
        observed: u64,
        /// Configured hard maximum.
        max: u64,
    },

    /// Checked integer arithmetic overflowed or underflowed (`CS-36`).
    #[error("numeric overflow in {context}")]
    NumericOverflow {
        /// Operation description.
        context: &'static str,
    },

    /// A filesystem or security policy boundary rejected the operation (e.g. symlink DB path).
    #[error("security boundary violation: {0}")]
    SecurityBoundary(String),

    /// Input bytes were not valid `UTF-8`.
    #[error("invalid UTF-8 input: {0}")]
    InvalidUtf8(String),

    /// Catalog lookup or pricing calculation failed.
    #[error("catalog pricing error: {0}")]
    Catalog(String),

    /// SQLite storage operation failed.
    #[error("sqlite storage error: {0}")]
    Storage(String),

    /// Local filesystem or loopback network I/O failed.
    #[error("I/O error: {0}")]
    Io(String),

    /// Trace graph structure was invalid (duplicate span, dangling parent, or cycle).
    #[error("invalid trace graph: {0}")]
    InvalidTrace(String),

    /// Internal synchronization lock was poisoned or invariant failed.
    #[error("internal stats error: {0}")]
    Internal(String),
}

impl StatsError {
    /// Construct a redacted [`Self::InvalidInput`] error.
    pub(crate) fn invalid_input(field: &'static str, reason: impl AsRef<str>) -> Self {
        Self::InvalidInput {
            field,
            reason: redact_secrets(reason.as_ref()),
        }
    }

    /// Construct a redacted [`Self::SecurityBoundary`] error.
    pub(crate) fn security_boundary(reason: impl AsRef<str>) -> Self {
        Self::SecurityBoundary(redact_secrets(reason.as_ref()))
    }

    /// Construct a redacted [`Self::Storage`] error.
    pub(crate) fn storage(reason: impl AsRef<str>) -> Self {
        Self::Storage(redact_secrets(reason.as_ref()))
    }

    /// Construct a redacted [`Self::Io`] error.
    pub(crate) fn io(reason: impl AsRef<str>) -> Self {
        Self::Io(redact_secrets(reason.as_ref()))
    }

    /// Construct a redacted [`Self::Catalog`] error.
    pub(crate) fn catalog(reason: impl AsRef<str>) -> Self {
        Self::Catalog(redact_secrets(reason.as_ref()))
    }

    /// Construct a redacted [`Self::InvalidTrace`] error.
    pub(crate) fn invalid_trace(reason: impl AsRef<str>) -> Self {
        Self::InvalidTrace(redact_secrets(reason.as_ref()))
    }

    /// Construct a redacted [`Self::Internal`] error.
    pub(crate) fn internal(reason: impl AsRef<str>) -> Self {
        Self::Internal(redact_secrets(reason.as_ref()))
    }

    /// Map a `rusqlite::Error` into a redacted [`Self::Storage`] error.
    pub(crate) fn from_sqlite(err: &rusqlite::Error) -> Self {
        Self::storage(err.to_string())
    }

    /// Map a `std::io::Error` into a redacted [`Self::Io`] error.
    pub(crate) fn from_io(err: &std::io::Error) -> Self {
        Self::io(err.to_string())
    }
}

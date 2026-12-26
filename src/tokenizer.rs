//! Offline BPE-class token estimator (`oms toks`) with bounded streaming memory (`CS-37`) and
//! exact `oms-model-catalog` USD cost estimation (`CS-36`).

mod format;
mod scanner;

use std::{fs::File, io::Read, path::Path};

pub use format::{format_cost_estimate_line, format_toks_table};
use oms_contracts::{RelativeResourcePath, TokenUsage};
use oms_model_catalog::{
    CostBreakdown, ModelPricing, PricingCalculator, bundled_catalog, normalize_provider_id,
};
use oms_platform_fs_safe::{ConfinedRoot, FsSafeError};
pub use scanner::TokenEncoding;
use serde::{Deserialize, Serialize};

use crate::{
    error::StatsError,
    store::BASIS_POINTS_DENOM,
    tokenizer::scanner::{count_tokens_str, find_streaming_split},
};

/// Default hard upper bound on input payload size processed by [`OfflineTokenizer`] (`16 MiB`,
/// `CS-37`).
pub const DEFAULT_MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;

/// Fixed streaming read buffer size (`64 KiB`) keeping tokenizer peak memory strictly `O(1)` in
/// input size (`CS-37`).
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Origin of text analyzed by [`OfflineTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TokenSource {
    /// Literal in-memory `UTF-8` string.
    Text,
    /// Streaming standard input or reader.
    Stdin,
    /// Local file path (display label only).
    File {
        /// Display label for the file.
        label: String,
    },
}

/// Token count result for a single [`TokenEncoding`] inside [`ToksReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodingTokenCount {
    /// Encoding identifier enum.
    pub encoding: TokenEncoding,
    /// Canonical encoding name (e.g. `"o200k_base"`).
    pub name: String,
    /// Representative models served by this encoding.
    pub model_families: String,
    /// Estimated token count.
    pub tokens: u64,
}

/// Multi-encoding token analysis report produced by [`OfflineTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToksReport {
    /// Source classification (`text`, `stdin`, or `file`).
    pub source: TokenSource,
    /// Exact `UTF-8` byte length.
    pub bytes: u64,
    /// Unicode scalar count (`str::chars().count()`).
    pub chars: u64,
    /// Logical line count (`0` for empty input; trailing newline does not add an extra blank line).
    pub lines: u64,
    /// Per-encoding token counts in canonical order.
    pub encodings: Vec<EncodingTokenCount>,
}

impl ToksReport {
    /// Look up the token count for `encoding` inside this report.
    pub fn tokens_for(&self, encoding: TokenEncoding) -> Option<u64> {
        self.encodings
            .iter()
            .find(|row| row.encoding == encoding)
            .map(|row| row.tokens)
    }
}

/// Exact `micro-USD` cost and context-window utilization estimate for tokenized input/output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCostEstimate {
    /// Canonical provider ID.
    pub provider: String,
    /// Model ID.
    pub model_id: String,
    /// Tokenizer encoding used.
    pub encoding: TokenEncoding,
    /// Prompt input tokens.
    pub input_tokens: u64,
    /// Expected completion output tokens.
    pub output_tokens: u64,
    /// Model context window in tokens (when known from catalog).
    pub context_window_tokens: Option<u64>,
    /// Input-token utilization of `context_window_tokens` in basis points (`0..=10_000`, capped at
    /// `u32::MAX` if input exceeds the window).
    pub context_utilization_bps: Option<u32>,
    /// Exact checked `micro-USD` breakdown from `oms_model_catalog::PricingCalculator`.
    pub cost: CostBreakdown,
}

/// Explicit custom pricing input for [`OfflineTokenizer::estimate_cost_with_pricing`].
#[derive(Debug, Clone, Copy)]
pub struct CustomCostEstimateRequest<'a> {
    /// Canonical provider ID label.
    pub provider: &'a str,
    /// Model ID label.
    pub model_id: &'a str,
    /// Tokenizer encoding associated with the model.
    pub encoding: TokenEncoding,
    /// Prompt input tokens.
    pub input_tokens: u64,
    /// Expected completion output tokens.
    pub output_tokens: u64,
    /// USD-per-million-token pricing rate card.
    pub pricing: &'a ModelPricing,
    /// Optional model context window size in tokens.
    pub context_window_tokens: Option<u64>,
}

/// Bounded-memory, pure-Rust offline tokenizer (`oms toks`) and `oms-model-catalog` cost
/// estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfflineTokenizer {
    max_input_bytes: u64,
}

impl Default for OfflineTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl OfflineTokenizer {
    /// Construct a tokenizer with [`DEFAULT_MAX_INPUT_BYTES`] (`16 MiB`).
    pub const fn new() -> Self {
        Self {
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
        }
    }

    /// Construct a tokenizer with an explicit hard input byte cap (`CS-37`).
    pub fn with_max_input_bytes(max_input_bytes: u64) -> Result<Self, StatsError> {
        if max_input_bytes == 0 {
            return Err(StatsError::invalid_input(
                "max_input_bytes",
                "must be greater than 0",
            ));
        }
        Ok(Self { max_input_bytes })
    }

    /// Return the configured maximum input byte cap.
    pub const fn max_input_bytes(&self) -> u64 {
        self.max_input_bytes
    }

    /// Estimate token count of `text` under a single [`TokenEncoding`], enforcing
    /// [`Self::max_input_bytes`].
    pub fn count_str(&self, text: &str, encoding: TokenEncoding) -> Result<u64, StatsError> {
        let bytes = u64::try_from(text.len()).unwrap_or(u64::MAX);
        if bytes > self.max_input_bytes {
            return Err(StatsError::LimitExceeded {
                resource: "tokenizer_input_bytes",
                observed: bytes,
                max: self.max_input_bytes,
            });
        }
        Ok(count_tokens_str(text, encoding))
    }

    /// Analyze an in-memory `UTF-8` string across every supported [`TokenEncoding`].
    pub fn analyze_str(&self, text: &str) -> Result<ToksReport, StatsError> {
        let bytes = u64::try_from(text.len()).unwrap_or(u64::MAX);
        if bytes > self.max_input_bytes {
            return Err(StatsError::LimitExceeded {
                resource: "tokenizer_input_bytes",
                observed: bytes,
                max: self.max_input_bytes,
            });
        }
        let mut state = StreamAccumulator::new(TokenSource::Text);
        state.ingest_str_segment(text);
        Ok(state.finish())
    }

    /// Analyze a streaming `UTF-8` reader (such as `stdin` or a file) in fixed `64 KiB` chunks so
    /// peak memory remains bounded regardless of total input size (`CS-37`).
    ///
    /// Fails closed with [`StatsError::LimitExceeded`] if the stream exceeds
    /// [`Self::max_input_bytes`] or [`StatsError::InvalidUtf8`] on malformed `UTF-8`.
    pub fn analyze_reader<R: Read>(
        &self,
        mut reader: R,
        source: TokenSource,
    ) -> Result<ToksReport, StatsError> {
        let mut raw_buf = vec![0_u8; STREAM_CHUNK_BYTES];
        let mut pending_bytes: Vec<u8> = Vec::new();
        let mut pending_text = String::new();
        let mut total_read = 0_u64;
        let mut acc = StreamAccumulator::new(source);

        loop {
            let read_len = reader
                .read(&mut raw_buf)
                .map_err(|err| StatsError::from_io(&err))?;
            if read_len == 0 {
                break;
            }
            total_read = total_read
                .checked_add(u64::try_from(read_len).unwrap_or(u64::MAX))
                .ok_or(StatsError::NumericOverflow {
                    context: "tokenizer stream byte count",
                })?;
            if total_read > self.max_input_bytes {
                return Err(StatsError::LimitExceeded {
                    resource: "tokenizer_input_bytes",
                    observed: total_read,
                    max: self.max_input_bytes,
                });
            }

            let chunk = raw_buf.get(..read_len).unwrap_or_default();
            pending_bytes.extend_from_slice(chunk);

            // Decode complete valid UTF-8 prefix, leaving at most 3 incomplete trailing bytes.
            match std::str::from_utf8(&pending_bytes) {
                Ok(valid) => {
                    pending_text.push_str(valid);
                    pending_bytes.clear();
                }
                Err(utf8_err) => {
                    let valid_up_to = utf8_err.valid_up_to();
                    if let Some(valid_slice) = pending_bytes.get(..valid_up_to) {
                        if let Ok(valid_str) = std::str::from_utf8(valid_slice) {
                            pending_text.push_str(valid_str);
                        }
                    }
                    if utf8_err.error_len().is_some() {
                        return Err(StatsError::InvalidUtf8(utf8_err.to_string()));
                    }
                    // Incomplete trailing multi-byte sequence: keep remainder for next read.
                    let remainder = pending_bytes
                        .get(valid_up_to..)
                        .unwrap_or_default()
                        .to_vec();
                    pending_bytes = remainder;
                }
            }

            if pending_text.len() >= STREAM_CHUNK_BYTES {
                let split = find_streaming_split(&pending_text);
                if split > 0 {
                    if let Some(ready) = pending_text.get(..split) {
                        acc.ingest_str_segment(ready);
                    }
                    let tail = pending_text.get(split..).unwrap_or_default().to_owned();
                    pending_text = tail;
                }
            }
        }

        if !pending_bytes.is_empty() {
            return Err(StatsError::InvalidUtf8(
                "truncated multi-byte UTF-8 sequence at end of stream".to_owned(),
            ));
        }
        if !pending_text.is_empty() {
            acc.ingest_str_segment(&pending_text);
        }

        Ok(acc.finish())
    }

    /// Analyze a workspace-confined file through [`ConfinedRoot`] (`oms-platform-fs-safe`),
    /// verifying descriptor metadata and streaming in fixed `64 KiB` chunks with explicit byte
    /// capping (`CS-34`, `CS-37`).
    pub fn analyze_confined_file(
        &self,
        root: &ConfinedRoot,
        relative_path: &RelativeResourcePath,
    ) -> Result<ToksReport, StatsError> {
        let label = relative_path.as_str();
        let file = root
            .open_file_readonly(label)
            .map_err(|err| map_fs_safe_error(&err, label))?;
        self.analyze_opened_regular_file(file, label)
    }

    /// Analyze a local regular file at `path` without check-then-use TOCTOU: opens the parent
    /// directory and leaf through [`ConfinedRoot`] (`O_NOFOLLOW | O_NONBLOCK` + `fstat` on Unix;
    /// `FILE_OPEN_REPARSE_POINT` + `FILE_TYPE_DISK` on Windows), verifies the open descriptor's
    /// metadata (`is_file()` and `len() <= max_input_bytes`), and streams in bounded chunks
    /// (`CS-34`, `CS-37`).
    ///
    /// Rejects symlinks, symlinked parent directories, directories, FIFOs (without blocking),
    /// sockets, and device nodes (such as `/dev/zero`).
    pub fn analyze_file_path(&self, path: &Path) -> Result<ToksReport, StatsError> {
        let display = path.display().to_string();
        let Some(file_name_os) = path.file_name() else {
            return Err(StatsError::invalid_input(
                "path",
                format!("`{display}` does not name a regular file; pass a file or literal text"),
            ));
        };
        let Some(file_name) = file_name_os.to_str() else {
            return Err(StatsError::invalid_input(
                "path",
                format!("`{display}` contains non-UTF-8 filename bytes"),
            ));
        };
        let parent = match path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => Path::new("."),
        };

        let root = ConfinedRoot::open(parent).map_err(|err| map_fs_safe_error(&err, &display))?;
        let file = root
            .open_file_readonly(file_name)
            .map_err(|err| map_fs_safe_error(&err, &display))?;
        self.analyze_opened_regular_file(file, &display)
    }

    fn analyze_opened_regular_file(
        self,
        file: File,
        label: &str,
    ) -> Result<ToksReport, StatsError> {
        let meta = file.metadata().map_err(|err| StatsError::from_io(&err))?;
        if !meta.file_type().is_file() {
            return Err(StatsError::invalid_input(
                "path",
                format!("`{label}` is not a regular file; pass a regular file or literal text"),
            ));
        }
        if meta.len() > self.max_input_bytes {
            return Err(StatsError::LimitExceeded {
                resource: "tokenizer_input_bytes",
                observed: meta.len(),
                max: self.max_input_bytes,
            });
        }
        self.analyze_reader(
            file,
            TokenSource::File {
                label: label.to_owned(),
            },
        )
    }

    /// Estimate exact USD cost for `input_tokens` and `output_tokens` using a bundled model from
    /// `oms-model-catalog`.
    pub fn estimate_cost_for_catalog_model(
        &self,
        input_tokens: u64,
        output_tokens: u64,
        provider: &str,
        model_id: &str,
    ) -> Result<TokenCostEstimate, StatsError> {
        let canonical_provider = normalize_provider_id(provider);
        let catalog = bundled_catalog();
        let catalog_model = catalog
            .find_model(&canonical_provider, model_id)
            .ok_or_else(|| {
                StatsError::catalog(format!(
                    "model `{canonical_provider}/{model_id}` not found in bundled catalog"
                ))
            })?;

        let pricing = catalog_model.pricing.as_ref().ok_or_else(|| {
            StatsError::catalog(format!(
                "model `{}/{}` has no pricing metadata in bundled catalog",
                catalog_model.provider, catalog_model.id
            ))
        })?;
        let encoding = TokenEncoding::for_model(&catalog_model.provider, &catalog_model.id);
        self.estimate_cost_with_pricing(CustomCostEstimateRequest {
            provider: &catalog_model.provider,
            model_id: &catalog_model.id,
            encoding,
            input_tokens,
            output_tokens,
            pricing,
            context_window_tokens: Some(catalog_model.context_window_tokens),
        })
    }

    /// Tokenize `text` with the model's inferred encoding and estimate exact USD cost using
    /// `oms-model-catalog` pricing.
    pub fn estimate_text_cost_for_catalog_model(
        &self,
        text: &str,
        expected_output_tokens: u64,
        provider: &str,
        model_id: &str,
    ) -> Result<TokenCostEstimate, StatsError> {
        let canonical_provider = normalize_provider_id(provider);
        let catalog = bundled_catalog();
        let catalog_model = catalog
            .find_model(&canonical_provider, model_id)
            .ok_or_else(|| {
                StatsError::catalog(format!(
                    "model `{canonical_provider}/{model_id}` not found in bundled catalog"
                ))
            })?;

        let pricing = catalog_model.pricing.as_ref().ok_or_else(|| {
            StatsError::catalog(format!(
                "model `{}/{}` has no pricing metadata in bundled catalog",
                catalog_model.provider, catalog_model.id
            ))
        })?;
        let encoding = TokenEncoding::for_model(&catalog_model.provider, &catalog_model.id);
        let input_tokens = self.count_str(text, encoding)?;
        self.estimate_cost_with_pricing(CustomCostEstimateRequest {
            provider: &catalog_model.provider,
            model_id: &catalog_model.id,
            encoding,
            input_tokens,
            output_tokens: expected_output_tokens,
            pricing,
            context_window_tokens: Some(catalog_model.context_window_tokens),
        })
    }

    /// Estimate exact USD cost under a custom [`ModelPricing`] rate card.
    pub fn estimate_cost_with_pricing(
        &self,
        request: CustomCostEstimateRequest<'_>,
    ) -> Result<TokenCostEstimate, StatsError> {
        let _ = self.max_input_bytes;
        let usage = TokenUsage {
            input_tokens: request.input_tokens,
            output_tokens: request.output_tokens,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        };
        let cost = PricingCalculator::calculate(usage, request.pricing)
            .map_err(|err| StatsError::catalog(err.to_string()))?;

        let context_utilization_bps = request.context_window_tokens.and_then(|window| {
            if window == 0 {
                return None;
            }
            let scaled = u128::from(request.input_tokens)
                .saturating_mul(u128::from(BASIS_POINTS_DENOM))
                .saturating_add(u128::from(window) / 2)
                / u128::from(window);
            Some(u32::try_from(scaled).unwrap_or(u32::MAX))
        });

        Ok(TokenCostEstimate {
            provider: request.provider.to_owned(),
            model_id: request.model_id.to_owned(),
            encoding: request.encoding,
            input_tokens: request.input_tokens,
            output_tokens: request.output_tokens,
            context_window_tokens: request.context_window_tokens,
            context_utilization_bps,
            cost,
        })
    }
}

fn map_fs_safe_error(err: &FsSafeError, label: &str) -> StatsError {
    match err {
        FsSafeError::SymlinkBlocked { .. } | FsSafeError::PathEscape { .. } => {
            StatsError::security_boundary(format!("refusing to tokenize `{label}`: {err}"))
        }
        FsSafeError::NotARegularFile { kind, .. } => StatsError::invalid_input(
            "path",
            format!("`{label}` is a {kind}, not a regular file; pass a file or literal text"),
        ),
        FsSafeError::NotADirectory { .. }
        | FsSafeError::InvalidPath { .. }
        | FsSafeError::AbsolutePathNotAllowed { .. }
        | FsSafeError::PathTraversal { .. }
        | FsSafeError::ReservedMetadataPath { .. } => {
            StatsError::invalid_input("path", format!("invalid file path `{label}`: {err}"))
        }
        _ => StatsError::io(err.to_string()),
    }
}

struct StreamAccumulator {
    source: TokenSource,
    bytes: u64,
    chars: u64,
    newlines: u64,
    ended_with_newline: bool,
    counts: Vec<(TokenEncoding, u64)>,
}

impl StreamAccumulator {
    fn new(source: TokenSource) -> Self {
        let counts = TokenEncoding::ALL.iter().map(|&enc| (enc, 0_u64)).collect();
        Self {
            source,
            bytes: 0,
            chars: 0,
            newlines: 0,
            ended_with_newline: false,
            counts,
        }
    }

    fn ingest_str_segment(&mut self, segment: &str) {
        if segment.is_empty() {
            return;
        }
        self.bytes = self
            .bytes
            .saturating_add(u64::try_from(segment.len()).unwrap_or(u64::MAX));
        let mut seg_chars = 0_u64;
        let mut seg_nl = 0_u64;
        for ch in segment.chars() {
            seg_chars = seg_chars.saturating_add(1);
            if ch == '\n' {
                seg_nl = seg_nl.saturating_add(1);
            }
        }
        self.chars = self.chars.saturating_add(seg_chars);
        self.newlines = self.newlines.saturating_add(seg_nl);
        self.ended_with_newline = segment.ends_with('\n');

        for (encoding, total) in &mut self.counts {
            *total = total.saturating_add(count_tokens_str(segment, *encoding));
        }
    }

    fn finish(self) -> ToksReport {
        let lines = if self.bytes == 0 {
            0
        } else if self.ended_with_newline {
            self.newlines
        } else {
            self.newlines.saturating_add(1)
        };

        let encodings = self
            .counts
            .into_iter()
            .map(|(encoding, tokens)| EncodingTokenCount {
                encoding,
                name: encoding.name().to_owned(),
                model_families: encoding.model_families().to_owned(),
                tokens,
            })
            .collect();

        ToksReport {
            source: self.source,
            bytes: self.bytes,
            chars: self.chars,
            lines,
            encodings,
        }
    }
}

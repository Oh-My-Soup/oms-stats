//! Pure-Rust BPE-class (`o200k_base`, `cl100k_base`, Claude, Qwen, `DeepSeek`, Llama, Gemini)
//! pretokenization scanner and calibrated piece token estimator.
//!
//! Operates directly on `UTF-8` `&str` slices with zero `unsafe`, zero regex compilation, and
//! zero raw slice indexing (`CS-15`, `CS-36`, `CS-37`).

use serde::{Deserialize, Serialize};

/// Supported offline tokenizer encoding families for `oms toks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenEncoding {
    /// `OpenAI` `o200k_base` (200k vocab: GPT-4o, o1, o3, GPT-5+).
    O200kBase,
    /// `OpenAI` `cl100k_base` (100k vocab: GPT-3.5, GPT-4).
    Cl100kBase,
    /// Anthropic Claude 3 / 3.5 / 4 generation (65k BPE-class vocab).
    ClaudeV3,
    /// Anthropic Claude 4.5+ / Opus 4.7+ generation.
    ClaudeV4,
    /// Alibaba Qwen 3 / 3.5 (248k multilingual/CJK vocab).
    Qwen3,
    /// `DeepSeek` V3 / R1 (128k BPE-class vocab).
    DeepSeekV3,
    /// Meta Llama 3 / 4 (128k–200k BPE vocab).
    Llama4,
    /// Google Gemini / Gemma (`SentencePiece` 256k vocab).
    Gemini,
}

impl TokenEncoding {
    /// All supported encodings in canonical `oms toks` table order.
    pub const ALL: &'static [Self] = &[
        Self::O200kBase,
        Self::Cl100kBase,
        Self::ClaudeV3,
        Self::ClaudeV4,
        Self::Qwen3,
        Self::DeepSeekV3,
        Self::Llama4,
        Self::Gemini,
    ];

    /// Canonical CLI display identifier for this encoding.
    pub const fn name(self) -> &'static str {
        match self {
            Self::O200kBase => "o200k_base",
            Self::Cl100kBase => "cl100k_base",
            Self::ClaudeV3 => "claude-v3",
            Self::ClaudeV4 => "claude-v4",
            Self::Qwen3 => "qwen3",
            Self::DeepSeekV3 => "deepseek-v3",
            Self::Llama4 => "llama4",
            Self::Gemini => "gemini",
        }
    }

    /// Human-readable summary of model families served by this encoding.
    pub const fn model_families(self) -> &'static str {
        match self {
            Self::O200kBase => "GPT-4o / o1 / o3 / GPT-5+",
            Self::Cl100kBase => "GPT-3.5 / GPT-4",
            Self::ClaudeV3 => "Claude 3 / 3.5 / 4",
            Self::ClaudeV4 => "Claude Opus 4.7+ / Sonnet 4.5+",
            Self::Qwen3 => "Qwen 3 / 3.5+",
            Self::DeepSeekV3 => "DeepSeek V3 / R1",
            Self::Llama4 => "Llama 3 / 4",
            Self::Gemini => "Gemini 2.5+ / Gemma",
        }
    }

    /// Infer the most appropriate [`TokenEncoding`] for a `(provider, model_id)` pair.
    pub fn for_model(provider: &str, model_id: &str) -> Self {
        let model_lower = model_id.to_ascii_lowercase();
        let prov_lower = provider.to_ascii_lowercase();

        if model_lower.contains("claude") || prov_lower == "anthropic" {
            if model_lower.contains("4-7")
                || model_lower.contains("4.7")
                || model_lower.contains("4-5")
                || model_lower.contains("4.5")
                || model_lower.contains("claude-5")
            {
                return Self::ClaudeV4;
            }
            return Self::ClaudeV3;
        }
        if model_lower.contains("gemini")
            || model_lower.contains("gemma")
            || prov_lower == "google"
            || prov_lower == "vertex"
        {
            return Self::Gemini;
        }
        if model_lower.contains("qwen") {
            return Self::Qwen3;
        }
        if model_lower.contains("deepseek") {
            return Self::DeepSeekV3;
        }
        if model_lower.contains("llama") {
            return Self::Llama4;
        }
        if model_lower.contains("gpt-3.5")
            || model_lower.starts_with("gpt-4-")
            || model_lower == "gpt-4"
            || model_lower.starts_with("gpt-4-turbo")
        {
            return Self::Cl100kBase;
        }
        Self::O200kBase
    }

    const fn profile(self) -> EncodingProfile {
        match self {
            Self::O200kBase => EncodingProfile {
                splitter: SplitGrammar::O200k,
                digit_group: 3,
                ascii_single_word_max: 9,
                ascii_subword_step: 5,
                upper_subword_step: 4,
                space_merge_width: 8,
                cjk_tokens_per_10_chars: 11,
                latin_ext_tokens_per_10_chars: 4,
                symbol_merge_width: 3,
            },
            Self::Cl100kBase => EncodingProfile {
                splitter: SplitGrammar::Cl100k,
                digit_group: 3,
                ascii_single_word_max: 7,
                ascii_subword_step: 4,
                upper_subword_step: 3,
                space_merge_width: 4,
                cjk_tokens_per_10_chars: 17,
                latin_ext_tokens_per_10_chars: 6,
                symbol_merge_width: 2,
            },
            Self::ClaudeV3 => EncodingProfile {
                splitter: SplitGrammar::Cl100k,
                digit_group: 3,
                ascii_single_word_max: 6,
                ascii_subword_step: 4,
                upper_subword_step: 3,
                space_merge_width: 4,
                cjk_tokens_per_10_chars: 15,
                latin_ext_tokens_per_10_chars: 5,
                symbol_merge_width: 2,
            },
            Self::ClaudeV4 => EncodingProfile {
                splitter: SplitGrammar::O200k,
                digit_group: 3,
                ascii_single_word_max: 8,
                ascii_subword_step: 5,
                upper_subword_step: 4,
                space_merge_width: 6,
                cjk_tokens_per_10_chars: 13,
                latin_ext_tokens_per_10_chars: 5,
                symbol_merge_width: 3,
            },
            Self::Qwen3 => EncodingProfile {
                splitter: SplitGrammar::SingleDigit,
                digit_group: 1,
                ascii_single_word_max: 8,
                ascii_subword_step: 5,
                upper_subword_step: 4,
                space_merge_width: 8,
                cjk_tokens_per_10_chars: 9,
                latin_ext_tokens_per_10_chars: 4,
                symbol_merge_width: 3,
            },
            Self::DeepSeekV3 => EncodingProfile {
                splitter: SplitGrammar::SingleDigit,
                digit_group: 1,
                ascii_single_word_max: 8,
                ascii_subword_step: 5,
                upper_subword_step: 4,
                space_merge_width: 6,
                cjk_tokens_per_10_chars: 10,
                latin_ext_tokens_per_10_chars: 5,
                symbol_merge_width: 3,
            },
            Self::Llama4 => EncodingProfile {
                splitter: SplitGrammar::O200k,
                digit_group: 3,
                ascii_single_word_max: 8,
                ascii_subword_step: 5,
                upper_subword_step: 4,
                space_merge_width: 8,
                cjk_tokens_per_10_chars: 14,
                latin_ext_tokens_per_10_chars: 5,
                symbol_merge_width: 3,
            },
            Self::Gemini => EncodingProfile {
                splitter: SplitGrammar::SingleDigit,
                digit_group: 1,
                ascii_single_word_max: 9,
                ascii_subword_step: 5,
                upper_subword_step: 4,
                space_merge_width: 4,
                cjk_tokens_per_10_chars: 11,
                latin_ext_tokens_per_10_chars: 4,
                symbol_merge_width: 2,
            },
        }
    }
}

#[derive(Clone, Copy)]
enum SplitGrammar {
    O200k,
    Cl100k,
    SingleDigit,
}

#[derive(Clone, Copy)]
struct EncodingProfile {
    splitter: SplitGrammar,
    digit_group: usize,
    ascii_single_word_max: usize,
    ascii_subword_step: usize,
    upper_subword_step: usize,
    space_merge_width: usize,
    cjk_tokens_per_10_chars: u64,
    latin_ext_tokens_per_10_chars: u64,
    symbol_merge_width: usize,
}

/// Count estimated BPE tokens in `text` for `encoding`.
pub(crate) fn count_tokens_str(text: &str, encoding: TokenEncoding) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let profile = encoding.profile();
    let mut total = 0_u64;
    let mut pos = 0_usize;

    while pos < text.len() {
        let end = match profile.splitter {
            SplitGrammar::O200k => next_piece_o200k(text, pos),
            SplitGrammar::Cl100k => next_piece_cl100k(text, pos, profile.digit_group),
            SplitGrammar::SingleDigit => next_piece_cl100k(text, pos, 1),
        };
        let safe_end = if end > pos && end <= text.len() && text.is_char_boundary(end) {
            end
        } else {
            advance_one_char(text, pos)
        };
        if let Some(piece) = text.get(pos..safe_end) {
            total = total.saturating_add(estimate_piece_tokens(piece, profile));
        }
        pos = safe_end;
    }

    total
}

/// Find a safe byte split point within a streaming `UTF-8` chunk `text` (preferably right after a
/// newline or whitespace run so tokens are not split mid-word across read buffers).
/// Returns `0` when the entire chunk should be retained until more input arrives or EOF.
pub(crate) fn find_streaming_split(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    if let Some(nl_pos) = text.rfind('\n') {
        return nl_pos.saturating_add(1);
    }
    for (idx, ch) in text.char_indices().rev() {
        if ch.is_whitespace() && idx > 0 {
            return idx;
        }
    }
    // Single unbroken token longer than chunk buffer: split cleanly at the end of `text`.
    text.len()
}

/// Estimate tokens contributed by a single pretokenized piece.
fn estimate_piece_tokens(piece: &str, profile: EncodingProfile) -> u64 {
    if piece.is_empty() {
        return 0;
    }

    let Some(first_ch) = piece.chars().next() else {
        return 0;
    };

    // Pure whitespace piece (spaces, tabs, newlines).
    if piece.chars().all(char::is_whitespace) {
        return estimate_whitespace_piece(piece, profile);
    }

    // Pure numeric chunk (pretokenizer already split into 1..=digit_group digits).
    if piece.chars().all(char::is_numeric) {
        let digits = piece.chars().count();
        return ceil_div_u64(
            u64::try_from(digits).unwrap_or(u64::MAX),
            u64::try_from(profile.digit_group.max(1)).unwrap_or(1),
        )
        .max(1);
    }

    // Strip optional single non-letter leading prefix (typically `' '` attached to a word/punct).
    let (has_leading_prefix, body) = if !first_ch.is_alphabetic() && !first_ch.is_numeric() {
        let tail = piece.get(first_ch.len_utf8()..).unwrap_or_default();
        if tail.is_empty() {
            (false, piece)
        } else {
            (true, tail)
        }
    } else {
        (false, piece)
    };

    // Word piece (letters + optional contraction suffix).
    if body.chars().next().is_some_and(char::is_alphabetic) {
        return estimate_word_piece(body, has_leading_prefix, profile);
    }

    // Punctuation / operator / emoji piece.
    estimate_symbol_piece(piece, profile)
}

fn estimate_whitespace_piece(piece: &str, profile: EncodingProfile) -> u64 {
    let mut tokens = 0_u64;
    let mut space_run = 0_usize;
    let mut newline_run = 0_usize;

    let flush_spaces = |run: &mut usize, acc: &mut u64| {
        if *run > 0 {
            let step = profile.space_merge_width.max(1);
            *acc = acc.saturating_add(ceil_div_u64(
                u64::try_from(*run).unwrap_or(u64::MAX),
                u64::try_from(step).unwrap_or(1),
            ));
            *run = 0;
        }
    };
    let flush_newlines = |run: &mut usize, acc: &mut u64| {
        if *run > 0 {
            *acc = acc.saturating_add(ceil_div_u64(u64::try_from(*run).unwrap_or(u64::MAX), 2));
            *run = 0;
        }
    };

    for ch in piece.chars() {
        if ch == '\n' {
            flush_spaces(&mut space_run, &mut tokens);
            newline_run = newline_run.saturating_add(1);
        } else if ch == '\r' {
            // Pair `\r\n` with `\n` rather than double-counting CRLF.
        } else if ch == ' ' {
            flush_newlines(&mut newline_run, &mut tokens);
            space_run = space_run.saturating_add(1);
        } else {
            flush_spaces(&mut space_run, &mut tokens);
            flush_newlines(&mut newline_run, &mut tokens);
            tokens = tokens.saturating_add(1);
        }
    }
    flush_spaces(&mut space_run, &mut tokens);
    flush_newlines(&mut newline_run, &mut tokens);
    tokens.max(1)
}

fn estimate_word_piece(body: &str, has_leading_prefix: bool, profile: EncodingProfile) -> u64 {
    // Pure ASCII word (the common case for English and source code).
    if body.is_ascii() {
        let len = body.len();
        let all_upper = len >= 2 && body.bytes().all(|byte| !byte.is_ascii_lowercase());
        if all_upper {
            if len <= 4 {
                return 1;
            }
            let extra = len.saturating_sub(4);
            let step = profile.upper_subword_step.max(1);
            return 1_u64.saturating_add(ceil_div_u64(
                u64::try_from(extra).unwrap_or(u64::MAX),
                u64::try_from(step).unwrap_or(1),
            ));
        }

        // Standard lowercase or Titlecase English/identifier word.
        let single_max = if has_leading_prefix {
            profile.ascii_single_word_max
        } else {
            profile.ascii_single_word_max.saturating_sub(1).max(4)
        };
        if len <= single_max {
            return 1;
        }
        let extra = len.saturating_sub(single_max);
        let step = profile.ascii_subword_step.max(1);
        return 1_u64.saturating_add(ceil_div_u64(
            u64::try_from(extra).unwrap_or(u64::MAX),
            u64::try_from(step).unwrap_or(1),
        ));
    }

    // Multilingual / non-ASCII word piece: partition CJK/Hangul vs Latin/other Unicode scripts.
    let mut cjk_chars = 0_u64;
    let mut latin_ext_chars = 0_u64;
    let mut other_bytes = 0_u64;

    for ch in body.chars() {
        if is_cjk_or_kana_or_hangul(ch) {
            cjk_chars = cjk_chars.saturating_add(1);
        } else if ch.is_ascii_alphabetic() || is_european_script(ch) {
            latin_ext_chars = latin_ext_chars.saturating_add(1);
        } else {
            other_bytes = other_bytes.saturating_add(u64::try_from(ch.len_utf8()).unwrap_or(4));
        }
    }

    let mut tokens = 0_u64;
    if cjk_chars > 0 {
        tokens = tokens.saturating_add(
            ceil_div_u64(
                cjk_chars.saturating_mul(profile.cjk_tokens_per_10_chars),
                10,
            )
            .max(1),
        );
    }
    if latin_ext_chars > 0 {
        tokens = tokens.saturating_add(
            ceil_div_u64(
                latin_ext_chars.saturating_mul(profile.latin_ext_tokens_per_10_chars),
                10,
            )
            .max(1),
        );
    }
    if other_bytes > 0 {
        tokens = tokens.saturating_add(ceil_div_u64(other_bytes, 2).max(1));
    }
    tokens.max(1)
}

fn estimate_symbol_piece(piece: &str, profile: EncodingProfile) -> u64 {
    if piece.is_ascii() {
        let trimmed = piece.trim_end_matches(['\r', '\n']);
        let trailing_nl = piece.len().saturating_sub(trimmed.len());
        let sym_len = trimmed.len();
        let sym_tokens = if sym_len == 0 {
            0
        } else {
            ceil_div_u64(
                u64::try_from(sym_len).unwrap_or(u64::MAX),
                u64::try_from(profile.symbol_merge_width.max(1)).unwrap_or(1),
            )
        };
        let nl_tokens = u64::from(trailing_nl > 0 && sym_len > 2);
        return sym_tokens.saturating_add(nl_tokens).max(1);
    }

    // Non-ASCII symbols & emoji: 4-byte UTF-8 emoji typically expand to ~2-3 byte-BPE tokens.
    let mut tokens = 0_u64;
    for ch in piece.chars() {
        let utf8_len = ch.len_utf8();
        let contribution = match utf8_len {
            1 | 2 => 1,
            3 => 2,
            _ => 3,
        };
        tokens = tokens.saturating_add(contribution);
    }
    tokens.max(1)
}

/// Pretokenize one piece using `o200k_base` split grammar starting at byte offset `pos`.
fn next_piece_o200k(text: &str, pos: usize) -> usize {
    if let Some(end) = match_word_o200k(text, pos) {
        return match_contraction_suffix(text, end);
    }
    if let Some(end) = match_digits(text, pos, 3) {
        return end;
    }
    if let Some(end) = match_punct(text, pos, true) {
        return end;
    }
    if let Some(end) = match_whitespace(text, pos) {
        return end;
    }
    advance_one_char(text, pos)
}

/// Pretokenize one piece using `cl100k_base` split grammar starting at byte offset `pos`.
fn next_piece_cl100k(text: &str, pos: usize, digit_group: usize) -> usize {
    let contr_end = match_contraction_suffix(text, pos);
    if contr_end > pos {
        return contr_end;
    }
    if let Some(end) = match_word_cl100k(text, pos) {
        return end;
    }
    if let Some(end) = match_digits(text, pos, digit_group) {
        return end;
    }
    if let Some(end) = match_punct(text, pos, false) {
        return end;
    }
    if let Some(end) = match_whitespace(text, pos) {
        return end;
    }
    advance_one_char(text, pos)
}

fn match_word_o200k(text: &str, pos: usize) -> Option<usize> {
    let (first_ch, first_len) = peek_char(text, pos)?;
    let prefix_pos = if first_ch != '\r'
        && first_ch != '\n'
        && !first_ch.is_alphabetic()
        && !first_ch.is_numeric()
    {
        Some(pos.saturating_add(first_len))
    } else {
        None
    };

    // Alt 1: optional prefix + upper* lower+
    if let Some(after_prefix) = prefix_pos {
        if let Some(end) = match_upper_then_lower(text, after_prefix) {
            return Some(end);
        }
    }
    if let Some(end) = match_upper_then_lower(text, pos) {
        return Some(end);
    }
    // Alt 2: optional prefix + upper+ lower*
    if let Some(after_prefix) = prefix_pos {
        if let Some(end) = match_upper_plus_lower_star(text, after_prefix) {
            return Some(end);
        }
    }
    match_upper_plus_lower_star(text, pos)
}

fn match_upper_then_lower(text: &str, pos: usize) -> Option<usize> {
    let mut cursor = pos;
    let mut last_other_letter_end: Option<usize> = None;
    while let Some((ch, len)) = peek_char(text, cursor) {
        if ch.is_uppercase() {
            cursor = cursor.saturating_add(len);
        } else if ch.is_alphabetic() && !ch.is_lowercase() {
            // Caseless scripts (CJK, Kana, Hangul, Arabic, etc.) match both sets in o200k.
            cursor = cursor.saturating_add(len);
            last_other_letter_end = Some(cursor);
        } else {
            break;
        }
    }
    if let Some((ch, len)) = peek_char(text, cursor) {
        if ch.is_lowercase() {
            let mut end = cursor.saturating_add(len);
            while let Some((next_ch, next_len)) = peek_char(text, end) {
                if next_ch.is_lowercase() || (next_ch.is_alphabetic() && !next_ch.is_uppercase()) {
                    end = end.saturating_add(next_len);
                } else {
                    break;
                }
            }
            return Some(end);
        }
    }
    last_other_letter_end
}

fn match_upper_plus_lower_star(text: &str, pos: usize) -> Option<usize> {
    let mut cursor = pos;
    while let Some((ch, len)) = peek_char(text, cursor) {
        if ch.is_uppercase() || (ch.is_alphabetic() && !ch.is_lowercase()) {
            cursor = cursor.saturating_add(len);
        } else {
            break;
        }
    }
    if cursor == pos {
        return None;
    }
    while let Some((ch, len)) = peek_char(text, cursor) {
        if ch.is_lowercase() || (ch.is_alphabetic() && !ch.is_uppercase()) {
            cursor = cursor.saturating_add(len);
        } else {
            break;
        }
    }
    Some(cursor)
}

fn match_word_cl100k(text: &str, pos: usize) -> Option<usize> {
    let (first_ch, first_len) = peek_char(text, pos)?;
    let start = if first_ch != '\r'
        && first_ch != '\n'
        && !first_ch.is_alphabetic()
        && !first_ch.is_numeric()
    {
        pos.saturating_add(first_len)
    } else {
        pos
    };
    let mut cursor = start;
    while let Some((ch, len)) = peek_char(text, cursor) {
        if ch.is_alphabetic() {
            cursor = cursor.saturating_add(len);
        } else {
            break;
        }
    }
    (cursor > start).then_some(cursor)
}

/// Match English contractions `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at `pos`.
fn match_contraction_suffix(text: &str, pos: usize) -> usize {
    let Some(tail) = text.get(pos..) else {
        return pos;
    };
    let mut chars = tail.chars();
    if chars.next() != Some('\'') {
        return pos;
    }
    let Some(first) = chars.next() else {
        return pos;
    };
    let lower_first = first.to_ascii_lowercase();
    if matches!(lower_first, 's' | 't' | 'm' | 'd') && first.is_ascii() {
        return pos.saturating_add(2);
    }
    if let Some(second) = chars.next() {
        if first.is_ascii() && second.is_ascii() {
            let pair = (lower_first, second.to_ascii_lowercase());
            if matches!(pair, ('r' | 'v', 'e') | ('l', 'l')) {
                return pos.saturating_add(3);
            }
        }
    }
    pos
}

fn match_digits(text: &str, pos: usize, max_digits: usize) -> Option<usize> {
    let mut cursor = pos;
    let mut count = 0_usize;
    while count < max_digits {
        let Some((ch, len)) = peek_char(text, cursor) else {
            break;
        };
        if ch.is_numeric() {
            cursor = cursor.saturating_add(len);
            count = count.saturating_add(1);
        } else {
            break;
        }
    }
    (count > 0).then_some(cursor)
}

fn match_punct(text: &str, pos: usize, include_slash_tail: bool) -> Option<usize> {
    let mut cursor = pos;
    if let Some((' ', len)) = peek_char(text, cursor) {
        cursor = cursor.saturating_add(len);
    }
    let punct_start = cursor;
    while let Some((ch, len)) = peek_char(text, cursor) {
        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
            cursor = cursor.saturating_add(len);
        } else {
            break;
        }
    }
    if cursor == punct_start {
        return None;
    }
    while let Some((ch, len)) = peek_char(text, cursor) {
        if ch == '\r' || ch == '\n' || (include_slash_tail && ch == '/') {
            cursor = cursor.saturating_add(len);
        } else {
            break;
        }
    }
    Some(cursor)
}

fn match_whitespace(text: &str, pos: usize) -> Option<usize> {
    let mut cursor = pos;
    while let Some((ch, len)) = peek_char(text, cursor) {
        if !ch.is_whitespace() {
            break;
        }
        if ch == '\r' || ch == '\n' {
            cursor = cursor.saturating_add(len);
            while let Some((nl_ch, nl_len)) = peek_char(text, cursor) {
                if nl_ch == '\r' || nl_ch == '\n' {
                    cursor = cursor.saturating_add(nl_len);
                } else {
                    break;
                }
            }
            return Some(cursor);
        }
        cursor = cursor.saturating_add(len);
    }
    if cursor == pos {
        return None;
    }
    // `\s+(?!\S)`: leave the last space before a non-whitespace word so the next piece owns it.
    if peek_char(text, cursor).is_some() {
        let mut prev_start = pos;
        let mut iter_pos = pos;
        while iter_pos < cursor {
            prev_start = iter_pos;
            iter_pos = advance_one_char(text, iter_pos);
        }
        if prev_start > pos {
            return Some(prev_start);
        }
    }
    Some(cursor)
}

fn peek_char(text: &str, pos: usize) -> Option<(char, usize)> {
    let ch = text.get(pos..)?.chars().next()?;
    Some((ch, ch.len_utf8()))
}

fn advance_one_char(text: &str, pos: usize) -> usize {
    peek_char(text, pos)
        .map_or(text.len(), |(_ch, len)| pos.saturating_add(len))
        .min(text.len())
}

const fn ceil_div_u64(numerator: u64, denominator: u64) -> u64 {
    if numerator == 0 || denominator == 0 {
        return 0;
    }
    numerator.saturating_sub(1) / denominator + 1
}

const fn is_cjk_or_kana_or_hangul(ch: char) -> bool {
    let code = ch as u32;
    matches!(
        code,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
    )
}

const fn is_european_script(ch: char) -> bool {
    let code = ch as u32;
    matches!(code, 0x00C0..=0x024F | 0x0370..=0x052F)
}

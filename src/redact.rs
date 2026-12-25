//! Fail-closed, boundary-aware secret redaction for logs, errors, span details, and dashboard
//! exports (`CS-54`, `CS-56`, `R19`).

/// Deterministic redaction marker replacing suspected credentials.
pub const REDACTED_MARKER: &str = "[REDACTED]";

/// Known provider/VCS/cloud secret prefixes that should never appear in telemetry or dashboards.
const SECRET_PREFIXES: &[&str] = &[
    "sk-ant-",
    "sk-proj-",
    "sk-svcacct-",
    "sk-or-v1-",
    "sk-",
    "github_pat_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxs-",
    "xoxa-",
    "AIza",
    "AKIA",
    "ASIA",
    "npm_",
];

/// Sensitive assignment / header keys whose following token value must be redacted.
const SENSITIVE_KEYS: &[&str] = &[
    "authorization",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
    "access_token",
    "refresh_token",
    "client_secret",
    "secret_key",
    "password",
    "passwd",
    "bearer",
    "basic",
];

/// Redact credentialed URL userinfo, auth headers, key/value secrets, and known API key tokens
/// from `input` without corrupting ordinary prose or identifiers.
pub fn redact_secrets(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let after_urls = redact_url_userinfo(input);
    let after_kv = redact_key_value_secrets(&after_urls);
    redact_prefixed_tokens(&after_kv)
}

/// Redact `scheme://user:pass@host` credentials to `scheme://[REDACTED]@host`.
fn redact_url_userinfo(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(scheme_pos) = rest.find("://") {
        let before_scheme = rest.get(..scheme_pos + 3).unwrap_or_default();
        out.push_str(before_scheme);
        let after_scheme = rest.get(scheme_pos + 3..).unwrap_or_default();

        // Authority runs until '/', '?', '#', or whitespace.
        let authority_end = after_scheme
            .find(|ch: char| ch == '/' || ch == '?' || ch == '#' || ch.is_whitespace())
            .unwrap_or(after_scheme.len());
        let authority = after_scheme.get(..authority_end).unwrap_or_default();

        if let Some(at_pos) = authority.rfind('@') {
            out.push_str(REDACTED_MARKER);
            out.push_str(authority.get(at_pos..).unwrap_or_default());
        } else {
            out.push_str(authority);
        }

        rest = after_scheme.get(authority_end..).unwrap_or_default();
    }
    out.push_str(rest);
    out
}

/// Redact values following sensitive key patterns such as `api_key=...`, `Authorization: Bearer ...`,
/// `Bearer <token>`, or `"token": "<value>"`.
fn redact_key_value_secrets(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;

    while pos < bytes.len() {
        if let Some((prefix_end, value_end)) = match_sensitive_assignment(input, pos) {
            out.push_str(input.get(pos..prefix_end).unwrap_or_default());
            out.push_str(REDACTED_MARKER);
            pos = value_end;
            continue;
        }
        let Some(ch) = input.get(pos..).and_then(|slice| slice.chars().next()) else {
            break;
        };
        out.push(ch);
        pos = pos.saturating_add(ch.len_utf8());
    }

    out
}

/// Attempt to match a sensitive key/value assignment starting at byte offset `pos`.
///
/// Returns `Some((value_start, value_end))` where `pos..value_start` is the preserved key +
/// delimiter and `value_start..value_end` is the secret value span to replace.
fn match_sensitive_assignment(input: &str, pos: usize) -> Option<(usize, usize)> {
    // Require a token boundary immediately before the key.
    if pos > 0 {
        let prev = input.get(..pos)?.chars().next_back()?;
        if is_ident_char(prev) {
            return None;
        }
    }

    let tail = input.get(pos..)?;
    let lower_prefix_len = tail.len().min(32);
    let mut probe_len = lower_prefix_len;
    while probe_len > 0 && !tail.is_char_boundary(probe_len) {
        probe_len = probe_len.saturating_sub(1);
    }
    let probe = tail.get(..probe_len)?.to_ascii_lowercase();

    for key in SENSITIVE_KEYS {
        if !probe.starts_with(key) {
            continue;
        }
        let after_key_rel = key.len();
        let after_key = tail.get(after_key_rel..)?;

        // Match `Bearer <token>` / `Basic <token>` (whitespace separated)
        if *key == "bearer" || *key == "basic" {
            let ws_len = count_leading_spaces(after_key);
            if ws_len == 0 {
                continue;
            }
            let val_tail = after_key.get(ws_len..)?;
            let val_len = scan_secret_value(val_tail);
            if val_len >= 6 {
                let value_start = pos.saturating_add(after_key_rel).saturating_add(ws_len);
                let value_end = value_start.saturating_add(val_len);
                return Some((value_start, value_end));
            }
            continue;
        }

        // Match optional closing quote + optional spaces + (`=` or `:`) + optional spaces + optional quote.
        let mut cursor = 0usize;
        if after_key.starts_with('"') || after_key.starts_with('\'') {
            cursor = cursor.saturating_add(1);
        }
        cursor = cursor.saturating_add(count_leading_spaces(after_key.get(cursor..)?));

        let sep = after_key.get(cursor..)?.chars().next()?;
        if sep != '=' && sep != ':' {
            continue;
        }
        cursor = cursor.saturating_add(1);
        cursor = cursor.saturating_add(count_leading_spaces(after_key.get(cursor..)?));

        let mut quote_char: Option<char> = None;
        if let Some(next_ch) = after_key.get(cursor..)?.chars().next() {
            if next_ch == '"' || next_ch == '\'' {
                quote_char = Some(next_ch);
                cursor = cursor.saturating_add(1);
            }
        }

        let val_tail = after_key.get(cursor..)?;
        // Handle `Authorization: Bearer <token>` by preserving `Bearer ` and redacting the token.
        let mut extra_prefix = 0usize;
        if *key == "authorization" {
            let auth_probe_len = val_tail.len().min(7);
            if val_tail.is_char_boundary(auth_probe_len) {
                let auth_lower = val_tail.get(..auth_probe_len)?.to_ascii_lowercase();
                if auth_lower.starts_with("bearer ") || auth_lower.starts_with("basic ") {
                    let scheme_len = if auth_lower.starts_with("bearer ") {
                        7
                    } else {
                        6
                    };
                    extra_prefix = scheme_len;
                }
            }
        }

        let secret_tail = val_tail.get(extra_prefix..)?;
        let val_len = match quote_char {
            Some(delim) => secret_tail
                .find([delim, '\n', '\r'])
                .unwrap_or(secret_tail.len()),
            None => scan_secret_value(secret_tail),
        };
        if val_len >= 4 {
            let value_start = pos
                .saturating_add(after_key_rel)
                .saturating_add(cursor)
                .saturating_add(extra_prefix);
            let value_end = value_start.saturating_add(val_len);
            return Some((value_start, value_end));
        }
    }

    None
}

/// Redact standalone tokens beginning with well-known API/VCS secret prefixes.
fn redact_prefixed_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;

    while pos < input.len() {
        let at_boundary = if pos == 0 {
            true
        } else {
            input
                .get(..pos)
                .and_then(|before| before.chars().next_back())
                .is_none_or(|ch| !is_ident_char(ch))
        };

        if at_boundary {
            if let Some(tail) = input.get(pos..) {
                if let Some(token_len) = match_prefixed_secret(tail) {
                    out.push_str(REDACTED_MARKER);
                    pos = pos.saturating_add(token_len);
                    continue;
                }
            }
        }

        let Some(ch) = input.get(pos..).and_then(|slice| slice.chars().next()) else {
            break;
        };
        out.push(ch);
        pos = pos.saturating_add(ch.len_utf8());
    }

    out
}

fn match_prefixed_secret(tail: &str) -> Option<usize> {
    for prefix in SECRET_PREFIXES {
        if tail.starts_with(prefix) {
            let token_len = scan_secret_value(tail);
            // Require enough entropy characters beyond the prefix to avoid redacting ordinary
            // identifiers like `sk-test` or `AIza`.
            let min_total = prefix.len().saturating_add(12);
            if token_len >= min_total {
                return Some(token_len);
            }
        }
    }
    None
}

fn count_leading_spaces(text: &str) -> usize {
    let mut count = 0usize;
    for ch in text.chars() {
        if ch == ' ' || ch == '\t' {
            count = count.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    count
}

fn scan_secret_value(text: &str) -> usize {
    let mut len = 0usize;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '+' | '/' | '=' | ':' | '~')
        {
            len = len.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    // Strip trailing sentence punctuation like `.` or `:` that is not part of the token.
    let mut trimmed = len;
    while trimmed > 0 {
        let Some(last_ch) = text
            .get(..trimmed)
            .and_then(|slice| slice.chars().next_back())
        else {
            break;
        };
        if matches!(last_ch, '.' | ':') {
            trimmed = trimmed.saturating_sub(last_ch.len_utf8());
        } else {
            break;
        }
    }
    trimmed
}

const fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'
}

/// Truncate `text` safely at a `UTF-8` character boundary to at most `max_bytes` bytes after
/// applying [`redact_secrets`].
pub(crate) fn redact_and_cap(text: &str, max_bytes: usize) -> String {
    let redacted = redact_secrets(text);
    if redacted.len() <= max_bytes {
        return redacted;
    }
    let mut cut = max_bytes;
    while cut > 0 && !redacted.is_char_boundary(cut) {
        cut = cut.saturating_sub(1);
    }
    redacted.get(..cut).unwrap_or_default().to_owned()
}

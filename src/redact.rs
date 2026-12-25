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
    "proxy-authorization",
    "proxy_authorization",
    "authorization",
    "set-cookie",
    "set_cookie",
    "cookie",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
    "access_token",
    "access-token",
    "refresh_token",
    "refresh-token",
    "client_secret",
    "client-secret",
    "secret_key",
    "secret-key",
    "access_key",
    "access-key",
    "private_key",
    "private-key",
    "password",
    "passwd",
    "token",
    "bearer",
    "basic",
];

/// Well-known HTTP `Authorization` / `Proxy-Authorization` authentication scheme names preserved
/// ahead of `[REDACTED]` so logs remain diagnosable without exposing credential material.
/// Unrecognized schemes fail closed by redacting both the scheme word and its credential payload.
const KNOWN_AUTH_SCHEMES: &[&str] = &[
    "bearer",
    "basic",
    "token",
    "apikey",
    "api-key",
    "api_key",
    "digest",
    "oauth",
    "oauth2",
    "aws4-hmac-sha256",
    "aws4-ecdsa-p256-sha256",
    "aws",
    "bot",
    "ssws",
    "negotiate",
    "ntlm",
    "hawk",
    "mac",
    "hmac",
    "hoba",
    "mutual",
    "scram-sha-1",
    "scram-sha-256",
    "vapid",
    "dpop",
    "gnap",
    "concealed",
    "signature",
    "sharedkey",
    "sharedkeylite",
    "jwt",
    "pat",
    "tma",
    "key",
];

/// Known HTTP `auth-param` keys (lowercased) that may follow a comma-stripped space in structured
/// authorization payloads (e.g. `AWS4-HMAC-SHA256`, `Digest`, `OAuth`).
const KNOWN_AUTH_PARAM_KEYS: &[&str] = &[
    "credential",
    "signedheaders",
    "signature",
    "nonce",
    "response",
    "cnonce",
    "qop",
    "nc",
    "opaque",
    "realm",
    "username",
    "uri",
    "algorithm",
    "id",
    "ts",
    "mac",
    "ext",
    "hash",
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

        // Authority runs until '/', '?', '#', whitespace, or enclosing quote/JSON/punctuation
        // delimiters so a slashless URL never consumes a subsequent URL or email address.
        let authority_end = after_scheme
            .find(is_url_authority_delimiter)
            .unwrap_or(after_scheme.len());
        let authority = after_scheme.get(..authority_end).unwrap_or_default();

        if let Some(at_pos) = authority.rfind('@') {
            if at_pos > 0 {
                out.push_str(REDACTED_MARKER);
                out.push_str(authority.get(at_pos..).unwrap_or_default());
            } else {
                out.push_str(authority);
            }
        } else {
            out.push_str(authority);
        }

        rest = after_scheme.get(authority_end..).unwrap_or_default();
    }
    out.push_str(rest);
    out
}

const fn is_url_authority_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '/' | '?' | '#' | '"' | '\'' | ',' | ';' | ')' | ']' | '}' | '<' | '>' | '\\' | '`'
        )
}

/// Redact values following sensitive key patterns such as `api_key=...`, `OPENAI_API_KEY=...`,
/// `Authorization: Bearer ...`, `Authorization: Token ...`, `Authorization: AWS4-HMAC-SHA256 ...`,
/// `Proxy-Authorization: ...`, `Cookie: ...`, `Bearer <token>`, or `"token": "<value>"`.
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
    // Disallow starting mid-word after an ASCII letter or digit, while permitting `_` and `-`
    // segment separators so prefixed env vars and headers (`OPENAI_API_KEY=...`,
    // `DB_PASSWORD=...`, `X-Auth-Token: ...`, `Proxy-Authorization: ...`) are matched.
    let prev = if pos > 0 {
        input.get(..pos)?.chars().next_back()
    } else {
        None
    };
    if prev.is_some_and(|ch| ch.is_ascii_alphanumeric()) {
        return None;
    }

    let tail = input.get(pos..)?;
    let lower_prefix_len = tail.len().min(32);
    let mut probe_len = lower_prefix_len;
    while probe_len > 0 && !tail.is_char_boundary(probe_len) {
        probe_len = probe_len.saturating_sub(1);
    }
    let probe = tail.get(..probe_len)?.to_ascii_lowercase();

    for &key in SENSITIVE_KEYS {
        if !probe.starts_with(key) {
            continue;
        }
        let after_key_rel = key.len();
        let after_key = tail.get(after_key_rel..)?;

        // Match standalone `Bearer <token>` / `Basic <token>` (whitespace separated).
        // Require a full identifier boundary (including `-` and `_`) so hyphenated prose like
        // `non-basic authentication` is never mangled.
        if key == "bearer" || key == "basic" {
            if prev.is_some_and(is_ident_char) {
                continue;
            }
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
        let is_auth_header = matches!(
            key,
            "authorization" | "proxy-authorization" | "proxy_authorization"
        );
        let is_cookie_header = matches!(key, "cookie" | "set-cookie" | "set_cookie");

        let (extra_prefix, val_len) = if is_auth_header {
            match match_auth_header_value(val_tail, quote_char) {
                Some(span) => span,
                None => continue,
            }
        } else if is_cookie_header {
            let scanned = match quote_char {
                Some(delim) => find_unescaped_quote_end(val_tail, delim),
                None => scan_cookie_header_value(val_tail),
            };
            let has_assignment = val_tail
                .get(..scanned)
                .is_some_and(|slice| slice.contains('='));
            if scanned >= 4 || (scanned >= 3 && has_assignment) {
                (0, scanned)
            } else {
                continue;
            }
        } else {
            let scanned = match quote_char {
                Some(delim) => find_unescaped_quote_end(val_tail, delim),
                None => scan_secret_value(val_tail),
            };
            if scanned >= 4 {
                (0, scanned)
            } else {
                continue;
            }
        };

        let value_start = pos
            .saturating_add(after_key_rel)
            .saturating_add(cursor)
            .saturating_add(extra_prefix);
        let value_end = value_start.saturating_add(val_len);
        return Some((value_start, value_end));
    }

    None
}

/// Match an HTTP `Authorization` or `Proxy-Authorization` value (quoted or unquoted).
///
/// For known schemes (`Bearer`, `Basic`, `Token`, `ApiKey`, `AWS4-HMAC-SHA256`, `Digest`, etc.)
/// followed by credentials, preserves `<Scheme><spaces>` and redacts the full credential payload
/// (single token or comma-separated `auth-param` list). For unrecognized schemes followed by
/// credentials, fails closed by redacting both the scheme word and credential payload.
fn match_auth_header_value(val_tail: &str, quote_char: Option<char>) -> Option<(usize, usize)> {
    if let Some(delim) = quote_char {
        let quoted_end = find_unescaped_quote_end(val_tail, delim);
        let quoted_val = val_tail.get(..quoted_end)?;
        if quoted_val.is_empty() || quoted_val == REDACTED_MARKER {
            return None;
        }
        let first_len = scan_auth_item(quoted_val);
        if first_len > 0 && first_len < quoted_end {
            let ws_len = count_leading_spaces(quoted_val.get(first_len..)?);
            let after_ws_offset = first_len.saturating_add(ws_len);
            if ws_len > 0 && after_ws_offset < quoted_end {
                let first_word = quoted_val.get(..first_len)?;
                let rest = quoted_val.get(after_ws_offset..)?;
                if is_known_auth_scheme(first_word) {
                    if rest == REDACTED_MARKER {
                        return None;
                    }
                    return Some((after_ws_offset, quoted_end.saturating_sub(after_ws_offset)));
                }
            }
        }
        return (quoted_end >= 4).then_some((0, quoted_end));
    }

    let first_len = scan_auth_item(val_tail);
    if first_len == 0 {
        return None;
    }
    let first_word = val_tail.get(..first_len)?;
    let ws_len = count_leading_spaces(val_tail.get(first_len..)?);

    if ws_len > 0 {
        let after_ws_offset = first_len.saturating_add(ws_len);
        let after_ws = val_tail.get(after_ws_offset..)?;
        if after_ws.starts_with(REDACTED_MARKER) {
            return None;
        }
        let cred_len = scan_auth_credential(after_ws);
        if cred_len > 0 {
            if is_known_auth_scheme(first_word) {
                return Some((after_ws_offset, cred_len));
            }
            let total_len = after_ws_offset.saturating_add(cred_len);
            return (total_len >= 4).then_some((0, total_len));
        }
    }

    if is_known_auth_scheme(first_word) {
        // Standalone scheme word with no credential payload (e.g. `Authorization: Bearer\n`).
        return None;
    }

    let trimmed = strip_trailing_sentence_punct(val_tail, first_len);
    (trimmed >= 4).then_some((0, trimmed))
}

fn is_known_auth_scheme(word: &str) -> bool {
    KNOWN_AUTH_SCHEMES
        .iter()
        .any(|scheme| word.eq_ignore_ascii_case(scheme))
}

fn is_known_auth_param_key(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("oauth_") || KNOWN_AUTH_PARAM_KEYS.contains(&lower.as_str())
}

/// Scan a single HTTP authorization token or `key=value` / `key="quoted"` `auth-param`.
fn scan_auth_item(text: &str) -> usize {
    if let Some(first_ch) = text.chars().next() {
        if first_ch == '"' || first_ch == '\'' {
            return scan_quoted_segment(text, first_ch);
        }
    }

    let mut len = 0usize;
    for ch in text.chars() {
        if is_secret_value_char(ch) || ch == ';' {
            len = len.saturating_add(ch.len_utf8());
            if ch == '=' {
                if let Some(after_eq) = text.get(len..) {
                    if let Some(quote) = after_eq.chars().next() {
                        if quote == '"' || quote == '\'' {
                            len = len.saturating_add(scan_quoted_segment(after_eq, quote));
                            break;
                        }
                    }
                }
            }
        } else {
            break;
        }
    }
    len
}

fn find_unescaped_quote_end(text: &str, delim: char) -> usize {
    let mut len = 0usize;
    let mut escaped = false;
    for ch in text.chars() {
        if ch == '\n' || ch == '\r' {
            break;
        }
        if escaped {
            escaped = false;
            len = len.saturating_add(ch.len_utf8());
            continue;
        }
        if ch == '\\' {
            escaped = true;
            len = len.saturating_add(ch.len_utf8());
            continue;
        }
        if ch == delim {
            break;
        }
        len = len.saturating_add(ch.len_utf8());
    }
    len
}

fn scan_quoted_segment(text: &str, delim: char) -> usize {
    let mut len = delim.len_utf8();
    let mut escaped = false;
    let rest = text.get(len..).unwrap_or_default();
    for ch in rest.chars() {
        if ch == '\n' || ch == '\r' {
            break;
        }
        len = len.saturating_add(ch.len_utf8());
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == delim {
            break;
        }
    }
    len
}

fn is_auth_param(item: &str) -> bool {
    let Some((name, value)) = item.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && !value.is_empty()
        && !value.bytes().all(|byte| byte == b'=')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Scan an HTTP `Authorization` credential payload (after any scheme): either a single token
/// (`token68`) or a comma-separated (or space-separated known-param) `auth-param` list such as
/// `Credential=..., SignedHeaders=..., Signature=...` or `username="...", response="..."`.
fn scan_auth_credential(text: &str) -> usize {
    let first_len = scan_auth_item(text);
    if first_len == 0 {
        return 0;
    }
    let first_item = text.get(..first_len).unwrap_or_default();
    let mut total = first_len;

    if is_auth_param(first_item) {
        loop {
            let rest = text.get(total..).unwrap_or_default();
            let ws_before = count_leading_spaces(rest);
            let after_ws_before = rest.get(ws_before..).unwrap_or_default();

            if after_ws_before.starts_with(',') {
                let after_comma = after_ws_before.get(1..).unwrap_or_default();
                let ws_after = count_leading_spaces(after_comma);
                let next_tail = after_comma.get(ws_after..).unwrap_or_default();
                let next_len = scan_auth_item(next_tail);
                let next_item = next_tail.get(..next_len).unwrap_or_default();
                if next_len > 0 && is_auth_param(next_item) {
                    total = total
                        .saturating_add(ws_before)
                        .saturating_add(1)
                        .saturating_add(ws_after)
                        .saturating_add(next_len);
                    continue;
                }
            } else if ws_before > 0 {
                let next_len = scan_auth_item(after_ws_before);
                let next_item = after_ws_before.get(..next_len).unwrap_or_default();
                if next_len > 0
                    && is_auth_param(next_item)
                    && next_item
                        .split_once('=')
                        .is_some_and(|(param_name, _)| is_known_auth_param_key(param_name))
                {
                    total = total.saturating_add(ws_before).saturating_add(next_len);
                    continue;
                }
            }
            break;
        }
    }

    strip_trailing_sentence_punct(text, total)
}

/// Scan an unquoted HTTP `Cookie` or `Set-Cookie` header value, spanning semicolon-separated
/// `name=value` pairs and attributes (`Cookie: a=1; session=secret; csrf=tok`).
fn scan_cookie_header_value(text: &str) -> usize {
    let first_len = scan_cookie_item(text);
    if first_len == 0 {
        return 0;
    }
    let mut total = first_len;
    loop {
        let rest = text.get(total..).unwrap_or_default();
        let ws_before = count_leading_spaces(rest);
        let after_ws_before = rest.get(ws_before..).unwrap_or_default();
        if !after_ws_before.starts_with(';') {
            break;
        }
        let after_semi = after_ws_before.get(1..).unwrap_or_default();
        let ws_after = count_leading_spaces(after_semi);
        let next_tail = after_semi.get(ws_after..).unwrap_or_default();
        let next_len = scan_cookie_item(next_tail);
        if next_len == 0 {
            break;
        }
        total = total
            .saturating_add(ws_before)
            .saturating_add(1)
            .saturating_add(ws_after)
            .saturating_add(next_len);
    }
    strip_trailing_sentence_punct(text, total)
}

fn scan_cookie_item(text: &str) -> usize {
    let mut len = 0usize;
    for ch in text.chars() {
        if is_secret_value_char(ch) {
            len = len.saturating_add(ch.len_utf8());
            if ch == '=' {
                if let Some(after_eq) = text.get(len..) {
                    if let Some(quote) = after_eq.chars().next() {
                        if quote == '"' {
                            len = len.saturating_add(scan_quoted_segment(after_eq, quote));
                            break;
                        }
                    }
                }
            }
        } else {
            break;
        }
    }
    len
}

/// Redact standalone tokens beginning with well-known API/VCS secret prefixes.
fn redact_prefixed_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;

    while pos < input.len() {
        // Require a non-alphanumeric leading boundary so tokens preceded by `-` or `_`
        // (e.g. `foo-sk-ant-...` or `env_ghp_...`) are redacted while substrings inside ordinary
        // words (e.g. `task-...`) are left untouched.
        let at_boundary = if pos == 0 {
            true
        } else {
            input
                .get(..pos)
                .and_then(|before| before.chars().next_back())
                .is_none_or(|ch| !ch.is_ascii_alphanumeric())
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
        if is_secret_value_char(ch) {
            len = len.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    strip_trailing_sentence_punct(text, len)
}

const fn is_secret_value_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(
            ch,
            '_' | '-' | '.' | '+' | '/' | '=' | ':' | '~' | '%' | '@' | '!' | '$' | '*'
        )
}

fn strip_trailing_sentence_punct(text: &str, len: usize) -> usize {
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

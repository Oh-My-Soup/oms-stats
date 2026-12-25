//! Strict HTML, attribute, and SVG text escaping (`XSS` prevention) paired with secret redaction.

use crate::redact::redact_secrets;

/// Escape all HTML/SVG metacharacters (`&`, `<`, `>`, `"`, `'`, `` ` ``) and strip `NUL` and
/// unsafe ASCII control characters (preserving `\n`, `\r`, `\t`).
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            '`' => out.push_str("&#x60;"),
            '\0' => {}
            control if control.is_control() && !matches!(control, '\n' | '\r' | '\t') => {}
            safe => out.push(safe),
        }
    }
    out
}

/// Apply [`redact_secrets`] followed by [`escape_html`] so neither credentials nor raw HTML/SVG
/// markup can ever be emitted into dashboard output.
pub(crate) fn escape_redacted_html(input: &str) -> String {
    let redacted = redact_secrets(input);
    escape_html(&redacted)
}

/// Truncate `text` to at most `max_chars` Unicode scalar values, appending `"..."` when shortened.
pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let prefix: String = text.chars().take(max_chars.saturating_sub(3)).collect();
    format!("{prefix}...")
}

/// Apply [`redact_secrets`], then [`truncate_chars`], then [`escape_html`].
///
/// Redacting before truncating ensures credentials crossing the truncation boundary are scrubbed
/// before delimiters (`@host`) or token lengths are clipped; escaping last ensures HTML entities
/// are never split mid-sequence.
pub(crate) fn escape_redacted_truncated_html(input: &str, max_chars: usize) -> String {
    let redacted = redact_secrets(input);
    let truncated = truncate_chars(&redacted, max_chars);
    escape_html(&truncated)
}

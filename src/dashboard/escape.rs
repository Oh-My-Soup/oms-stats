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

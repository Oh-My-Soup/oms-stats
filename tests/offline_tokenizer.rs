//! Integration tests for `OfflineTokenizer` (`oms toks`): BPE/cl100k/o200k-class accuracy,
//! streaming chunked UTF-8 readers, bounded memory enforcement, confined file reads, and
//! `oms-model-catalog` cost estimation.

use std::{
    fmt::Write,
    io::{self, Read},
};

use oms_contracts::RelativeResourcePath;
use oms_model_catalog::{ModelPricing, bundled_catalog};
use oms_platform_fs_safe::ConfinedRoot;
use oms_stats::{
    CustomCostEstimateRequest, OfflineTokenizer, StatsError, TokenEncoding, TokenSource,
    format_cost_estimate_line, format_toks_table,
};
use tempfile::TempDir;

/// Reader wrapper that yields at most `step` bytes per `read()` call to stress multi-byte `UTF-8`
/// and word-boundary chunk stitching.
struct TinyChunkReader<'a> {
    data: &'a [u8],
    offset: usize,
    step: usize,
}

impl Read for TinyChunkReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.offset >= self.data.len() {
            return Ok(0);
        }
        let avail = self.data.len() - self.offset;
        let to_copy = avail.min(self.step).min(buf.len());
        buf[..to_copy].copy_from_slice(&self.data[self.offset..self.offset + to_copy]);
        self.offset += to_copy;
        Ok(to_copy)
    }
}

#[test]
fn estimates_english_prose_code_numbers_and_multilingual_text_accurately() {
    let tok = OfflineTokenizer::new();

    // Empty string always yields 0 across every encoding.
    let empty = tok.analyze_str("").unwrap();
    assert_eq!(empty.bytes, 0);
    assert_eq!(empty.chars, 0);
    assert_eq!(empty.lines, 0);
    for row in &empty.encodings {
        assert_eq!(row.tokens, 0);
    }

    // Classic pangram: 9 short English words -> 9 tokens in o200k_base and cl100k_base.
    let pangram = "The quick brown fox jumps over the lazy dog";
    assert_eq!(tok.count_str(pangram, TokenEncoding::O200kBase).unwrap(), 9);
    assert_eq!(
        tok.count_str(pangram, TokenEncoding::Cl100kBase).unwrap(),
        9
    );

    // Contractions and numbers: o200k/cl100k group 1..3 digits per token, whereas Qwen3/Gemini
    // split single digits so long digit strings cost strictly more tokens in single-digit vocabs.
    let digits = "123456789012";
    let o200k_digits = tok.count_str(digits, TokenEncoding::O200kBase).unwrap();
    let qwen_digits = tok.count_str(digits, TokenEncoding::Qwen3).unwrap();
    assert_eq!(o200k_digits, 4);
    assert_eq!(qwen_digits, 12);

    // CJK text: Qwen3/DeepSeekV3 have large CJK vocabularies and should tokenize CJK text in
    // strictly fewer tokens than cl100k_base.
    let cjk = "人工智能统计与离线分词器测试用于验证多语言编码效率差异";
    let qwen_cjk = tok.count_str(cjk, TokenEncoding::Qwen3).unwrap();
    let cl100k_cjk = tok.count_str(cjk, TokenEncoding::Cl100kBase).unwrap();
    assert!(qwen_cjk > 0);
    assert!(qwen_cjk < cl100k_cjk);

    // Rust code sample should fall in realistic ~2.5..5.5 chars/token range.
    let rust_code = r"
pub fn compute_total(values: &[u64]) -> Option<u64> {
    let mut sum = 0_u64;
    for &item in values {
        sum = sum.checked_add(item)?;
    }
    Some(sum)
}
";
    let code_report = tok.analyze_str(rust_code).unwrap();
    let o200k_code = code_report.tokens_for(TokenEncoding::O200kBase).unwrap();
    assert!((25..=75).contains(&o200k_code), "got {o200k_code} tokens");
    assert_eq!(code_report.lines, 8);

    // Multi-encoding table formatting renders cleanly and sanitizes control sequences.
    let table = format_toks_table(&code_report);
    assert!(table.contains("o200k_base"));
    assert!(table.contains("cl100k_base"));
    assert!(table.contains("claude-v4"));
    assert!(table.contains("qwen3"));
    assert!(table.contains("gemini"));
}

#[test]
fn streaming_reader_handles_split_utf8_boundaries_and_matches_in_memory_counts() {
    let tok = OfflineTokenizer::new();
    let mut payload = String::new();
    for line_idx in 0..1_200 {
        writeln!(
            payload,
            "line {line_idx}: café naïve résumé 🚀 日本語トークン化テスト fn alpha_beta() {{ return 42; }}"
        )
        .unwrap();
    }
    assert!(
        payload.len() > 80_000,
        "payload should span multiple 64 KiB stream chunks"
    );

    let direct = tok.analyze_str(&payload).unwrap();
    // Feed 5 bytes per read so 2-, 3-, and 4-byte UTF-8 sequences split across reads constantly.
    let tiny = TinyChunkReader {
        data: payload.as_bytes(),
        offset: 0,
        step: 5,
    };
    let streamed = tok.analyze_reader(tiny, TokenSource::Stdin).unwrap();

    assert_eq!(streamed.bytes, direct.bytes);
    assert_eq!(streamed.chars, direct.chars);
    assert_eq!(streamed.lines, direct.lines);
    assert_eq!(streamed.encodings, direct.encodings);
}

#[test]
fn enforces_bounded_memory_limits_and_fails_closed_on_invalid_utf8_or_symlinks() {
    let small_tok = OfflineTokenizer::with_max_input_bytes(64).unwrap();
    let oversized = "a".repeat(65);
    assert!(matches!(
        small_tok.count_str(&oversized, TokenEncoding::O200kBase),
        Err(StatsError::LimitExceeded {
            resource: "tokenizer_input_bytes",
            observed: 65,
            max: 64,
        })
    ));
    assert!(matches!(
        small_tok.analyze_reader(oversized.as_bytes(), TokenSource::Stdin),
        Err(StatsError::LimitExceeded {
            resource: "tokenizer_input_bytes",
            ..
        })
    ));

    // Invalid UTF-8 bytes fail closed.
    let bad_utf8: &[u8] = &[0xFF, 0xFE, 0x00];
    assert!(matches!(
        small_tok.analyze_reader(bad_utf8, TokenSource::Stdin),
        Err(StatsError::InvalidUtf8(_))
    ));

    // Truncated multi-byte UTF-8 at EOF fails closed.
    let truncated_utf8: &[u8] = &[b'h', b'i', 0xF0, 0x9F];
    assert!(matches!(
        small_tok.analyze_reader(truncated_utf8, TokenSource::Stdin),
        Err(StatsError::InvalidUtf8(_))
    ));

    // Confined file reading enforces bounds too.
    let temp = TempDir::new().unwrap();
    let ok_path = temp.path().join("small.txt");
    let big_path = temp.path().join("big.txt");
    std::fs::write(&ok_path, "hello confined world\n").unwrap();
    std::fs::write(&big_path, "x".repeat(128)).unwrap();

    let confined = ConfinedRoot::open(temp.path()).unwrap();
    let ok_report = small_tok
        .analyze_confined_file(
            &confined,
            &RelativeResourcePath::parse("small.txt").unwrap(),
        )
        .unwrap();
    assert_eq!(ok_report.lines, 1);
    // "hello" + " confined" + " world" + "\n" = 4 tokens in o200k_base.
    assert_eq!(ok_report.tokens_for(TokenEncoding::O200kBase), Some(4));

    assert!(matches!(
        small_tok
            .analyze_confined_file(&confined, &RelativeResourcePath::parse("big.txt").unwrap()),
        Err(StatsError::LimitExceeded {
            resource: "tokenizer_input_bytes",
            ..
        })
    ));

    // Passing a directory fails cleanly.
    assert!(matches!(
        small_tok.analyze_file_path(temp.path()),
        Err(StatsError::InvalidInput { field: "path", .. })
    ));

    // Passing a symlink fails closed on Unix (both direct and confined).
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link = temp.path().join("link.txt");
        symlink(&ok_path, &link).unwrap();
        assert!(matches!(
            small_tok.analyze_file_path(&link),
            Err(StatsError::SecurityBoundary(_))
        ));
        assert!(
            small_tok
                .analyze_confined_file(&confined, &RelativeResourcePath::parse("link.txt").unwrap())
                .is_err()
        );
    }

    // Exact byte cap boundary succeeds while cap + 1 fails closed.
    let exact_cap = "x".repeat(64);
    assert!(
        small_tok
            .analyze_reader(exact_cap.as_bytes(), TokenSource::Stdin)
            .is_ok()
    );
}

#[test]
fn estimates_exact_usd_cost_using_oms_model_catalog_pricing() {
    let tok = OfflineTokenizer::new();
    let catalog = bundled_catalog();
    let priced_model = catalog
        .models()
        .iter()
        .find(|mdl| {
            mdl.pricing
                .as_ref()
                .is_some_and(|pricing| !pricing.is_zero_cost())
                && mdl.context_window_tokens > 0
        })
        .expect("bundled catalog should have at least one priced model");

    let estimate = tok
        .estimate_cost_for_catalog_model(100_000, 10_000, &priced_model.provider, &priced_model.id)
        .unwrap();
    assert!(estimate.cost.total_micro_usd > 0);
    assert_eq!(
        estimate.context_window_tokens,
        Some(priced_model.context_window_tokens)
    );
    assert!(estimate.context_utilization_bps.is_some());

    let text_estimate = tok
        .estimate_text_cost_for_catalog_model(
            "Analyze the quarterly rollup performance across models.",
            500,
            &priced_model.provider,
            &priced_model.id,
        )
        .unwrap();
    assert!(text_estimate.input_tokens >= 6);
    assert!(text_estimate.cost.total_micro_usd > 0);

    let line = format_cost_estimate_line(&text_estimate);
    assert!(line.contains(&priced_model.id));
    assert!(line.contains('$'));

    // Exact checked custom pricing verification: 500k in @ $2/MTok ($1.00) + 100k out @ $10/MTok ($1.00) = $2.00.
    let custom = tok
        .estimate_cost_with_pricing(CustomCostEstimateRequest {
            provider: "custom",
            model_id: "test-model",
            encoding: TokenEncoding::O200kBase,
            input_tokens: 500_000,
            output_tokens: 100_000,
            pricing: &ModelPricing::new(2.0, 10.0, 0.2, 2.5),
            context_window_tokens: Some(1_000_000),
        })
        .unwrap();
    assert_eq!(custom.cost.total_micro_usd, 2_000_000);
    assert_eq!(custom.context_utilization_bps, Some(5_000));

    // Unknown catalog model fails closed.
    assert!(matches!(
        tok.estimate_cost_for_catalog_model(100, 10, "unknown-provider", "nonexistent-model"),
        Err(StatsError::Catalog(_))
    ));
}

#[test]
fn analyze_file_path_rejects_non_regular_files_fifos_and_device_nodes() {
    use std::path::Path;

    let tok = OfflineTokenizer::with_max_input_bytes(128).unwrap();
    let temp = TempDir::new().unwrap();

    // Regular file succeeds through analyze_file_path, and oversized file fails via descriptor len.
    let regular = temp.path().join("sample.txt");
    std::fs::write(&regular, "hello regular file\n").unwrap();
    let report = tok.analyze_file_path(&regular).unwrap();
    assert_eq!(report.lines, 1);
    assert_eq!(report.bytes, 19);

    let oversized = temp.path().join("oversized.txt");
    std::fs::write(&oversized, "a".repeat(256)).unwrap();
    assert!(matches!(
        tok.analyze_file_path(&oversized),
        Err(StatsError::LimitExceeded {
            resource: "tokenizer_input_bytes",
            observed: 256,
            max: 128,
        })
    ));

    // Path without a file name fails closed as invalid input.
    assert!(matches!(
        tok.analyze_file_path(Path::new(".")),
        Err(StatsError::InvalidInput { field: "path", .. })
    ));

    #[cfg(unix)]
    {
        use std::{os::unix::fs::symlink, process::Command};

        // Device node (/dev/zero) must be rejected immediately as a non-regular file (not
        // streamed up to max_input_bytes).
        assert!(matches!(
            tok.analyze_file_path(Path::new("/dev/zero")),
            Err(StatsError::InvalidInput { field: "path", .. })
        ));

        // Named pipe (FIFO) must be rejected immediately without blocking for a writer.
        let fifo = temp.path().join("named.fifo");
        let mkfifo_status = Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo should be available on Unix");
        assert!(mkfifo_status.success(), "mkfifo failed");
        assert!(matches!(
            tok.analyze_file_path(&fifo),
            Err(StatsError::InvalidInput { field: "path", .. })
        ));

        let confined = ConfinedRoot::open(temp.path()).unwrap();
        assert!(matches!(
            tok.analyze_confined_file(
                &confined,
                &RelativeResourcePath::parse("named.fifo").unwrap()
            ),
            Err(StatsError::InvalidInput { field: "path", .. })
        ));

        // Symlinked parent directory fails closed with SecurityBoundary.
        let real_dir = temp.path().join("real-sub");
        std::fs::create_dir(&real_dir).unwrap();
        let nested_file = real_dir.join("inside.txt");
        std::fs::write(&nested_file, "ok").unwrap();
        let linked_dir = temp.path().join("linked-sub");
        symlink(&real_dir, &linked_dir).unwrap();
        assert!(matches!(
            tok.analyze_file_path(&linked_dir.join("inside.txt")),
            Err(StatsError::SecurityBoundary(_))
        ));

        // Confined symlink also maps to SecurityBoundary.
        let link = temp.path().join("sym.txt");
        symlink(&regular, &link).unwrap();
        assert!(matches!(
            tok.analyze_confined_file(&confined, &RelativeResourcePath::parse("sym.txt").unwrap()),
            Err(StatsError::SecurityBoundary(_))
        ));
    }
}

#[test]
fn toks_table_and_cost_estimate_line_redact_secrets_and_sanitize_terminal_escapes() {
    use oms_stats::{REDACTED_MARKER, ToksReport};

    let tok = OfflineTokenizer::new();
    let mut report: ToksReport = tok.analyze_str("sample text").unwrap();
    report.source = TokenSource::File {
        label: "/tmp/https://alice:p@ssw0rd!2026@host/v1?api_key=abc%2Fsecret%3Dvalue \x1b[31mred\x1b[0m"
            .to_owned(),
    };
    report.encodings[0].name = "enc-DB_PASSWORD=my$ecret!99\x1b[2J".to_owned();
    report.encodings[0].model_families =
        "family sk-ant-api03-abcdefghijklmnopqrstuv \u{202E}bidi".to_owned();

    let table = format_toks_table(&report);
    for leaked in [
        "p@ssw0rd",
        "abc%2F",
        "%3Dvalue",
        "my$ecret",
        "sk-ant-api03",
        "abcdefghijklmnopqrstuv",
    ] {
        assert!(
            !table.contains(leaked),
            "toks table leaked secret fragment `{leaked}`:\n{table}"
        );
    }
    assert!(!table.contains('\x1b'));
    assert!(!table.contains('\u{202E}'));
    assert!(table.contains(REDACTED_MARKER));

    let estimate = tok
        .estimate_cost_with_pricing(CustomCostEstimateRequest {
            provider: "custom api_key=abcd%2Fsecret\x1b[31m",
            model_id: "model-sk-proj-supersecret1234567890",
            encoding: TokenEncoding::O200kBase,
            input_tokens: 1_000,
            output_tokens: 200,
            pricing: &ModelPricing::new(1.0, 2.0, 0.1, 1.25),
            context_window_tokens: Some(100_000),
        })
        .unwrap();
    let cost_line = format_cost_estimate_line(&estimate);
    for leaked in ["abcd%2Fsecret", "sk-proj-", "supersecret1234567890"] {
        assert!(
            !cost_line.contains(leaked),
            "cost estimate line leaked secret fragment `{leaked}`:\n{cost_line}"
        );
    }
    assert!(!cost_line.contains('\x1b'));
    assert!(cost_line.contains(REDACTED_MARKER));
}

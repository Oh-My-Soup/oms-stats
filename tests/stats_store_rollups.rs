//! Integration tests for `StatsStore` SQLite WAL persistence, trigger-backed rollups,
//! USD/AIU aggregation, calendar time series, private permissions, and Windows-safe cleanup.

use oms_contracts::{LogicalCallId, ProviderFinishReason, SessionId, TokenUsage, TurnId};
use oms_model_catalog::{ModelPricing, bundled_catalog};
use oms_stats::{
    AgentRole, AiuNormalizationPolicy, AiuReport, ModelKey, NANO_AIU_PER_AIU, ProjectKey,
    ProviderKey, StatsError, StatsFilter, StatsRecordId, StatsStore, TimeGranularity, TimeRange,
    ToolCallRecord, ToolName, TurnUsageRecord, format_micro_usd, format_nano_aiu,
    format_stats_summary_text,
};
use tempfile::TempDir;

const HOUR_MS: u64 = 3_600_000;
const DAY_MS: u64 = 86_400_000;

/// UTC timestamp helper for `2026-06-15 00:00:00Z` (a Monday).
const MONDAY_2026_06_15_MS: u64 = 1_781_481_600_000;

fn sample_turn(
    session: u64,
    record: &str,
    project: &str,
    provider: &str,
    model: &str,
    timestamp_unix_ms: u64,
    usage: TokenUsage,
) -> TurnUsageRecord {
    TurnUsageRecord {
        record_id: StatsRecordId::new(record).unwrap(),
        session_id: SessionId::new(session),
        turn_id: TurnId::new(1),
        project: ProjectKey::new(project).unwrap(),
        provider: ProviderKey::new(provider).unwrap(),
        model: ModelKey::new(model).unwrap(),
        agent_role: AgentRole::Main,
        timestamp_unix_ms,
        duration_ms: Some(1_000),
        ttft_ms: Some(200),
        usage,
        cache_write_tokens: 0,
        cost: None,
        uncached_input_cost_micro_usd: None,
        cost_unpriced: false,
        aiu: AiuReport::NotApplicable,
        finish_reason: ProviderFinishReason::Stop,
        error_summary: None,
    }
}

#[test]
fn ingest_idempotent_upserts_and_materializes_cross_session_rollups() {
    let store = StatsStore::open_in_memory().unwrap();
    let catalog = bundled_catalog();
    let sonnet = catalog
        .models()
        .iter()
        .find(|mdl| mdl.provider == "anthropic" && !mdl.pricing.is_zero_cost())
        .expect("bundled catalog must include a priced anthropic model");

    let mut turn_first = sample_turn(
        10,
        "turn-a",
        "/work/alpha",
        "anthropic",
        &sonnet.id,
        MONDAY_2026_06_15_MS + 15 * 60_000,
        TokenUsage {
            input_tokens: 100_000,
            output_tokens: 10_000,
            cached_input_tokens: 40_000,
            reasoning_tokens: 2_000,
        },
    );
    turn_first.cache_write_tokens = 20_000;
    turn_first.duration_ms = Some(2_000);
    turn_first.ttft_ms = Some(300);

    let mut turn_second = sample_turn(
        11,
        "turn-b",
        "/work/beta",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS + HOUR_MS + 30 * 60_000,
        TokenUsage {
            input_tokens: 50_000,
            output_tokens: 5_000,
            cached_input_tokens: 0,
            reasoning_tokens: 500,
        },
    );
    turn_second.finish_reason = ProviderFinishReason::Error;
    turn_second.error_summary =
        Some("upstream failed with key sk-ant-secretvalue1234567890".to_owned());
    turn_second.duration_ms = Some(500);
    turn_second.ttft_ms = Some(100);

    store
        .record_turns(&[turn_first.clone(), turn_second])
        .unwrap();
    assert_eq!(store.pending_dirty_hours().unwrap(), 2);

    // Re-ingest turn_first with identical key: must update idempotently without double counting.
    store.record_turn(&turn_first).unwrap();

    let report = store.refresh_rollups().unwrap();
    assert_eq!(report.refreshed_hours, 2);
    assert_eq!(report.refreshed_sessions, 2);
    assert_eq!(store.pending_dirty_hours().unwrap(), 0);

    let overall = store.query_overall(&StatsFilter::default()).unwrap();
    assert_eq!(overall.turn_count, 2);
    assert_eq!(overall.successful_turns, 1);
    assert_eq!(overall.failed_turns, 1);
    assert_eq!(overall.error_rate_bps, 5_000);
    assert_eq!(overall.input_tokens, 150_000);
    assert_eq!(overall.output_tokens, 15_000);
    assert_eq!(overall.cached_input_tokens, 40_000);
    assert_eq!(overall.cache_write_tokens, 20_000);
    assert_eq!(overall.reasoning_tokens, 2_500);
    assert_eq!(overall.total_tokens, 185_000);
    assert!(overall.cost.total_micro_usd > 0);
    assert!(overall.aiu.normalized_nano_aiu > 0);
    assert_eq!(overall.avg_duration_ms, Some(1_250));
    assert_eq!(overall.avg_ttft_ms, Some(200));

    let by_model = store.query_by_model(&StatsFilter::default()).unwrap();
    assert_eq!(by_model.len(), 2);

    let by_project = store.query_by_project(&StatsFilter::default()).unwrap();
    assert_eq!(by_project.len(), 2);

    let alpha_filter = StatsFilter {
        project: Some(ProjectKey::new("/work/alpha").unwrap()),
        ..StatsFilter::default()
    };
    let alpha_overall = store.query_overall(&alpha_filter).unwrap();
    assert_eq!(alpha_overall.turn_count, 1);
    assert_eq!(alpha_overall.cache_hit_rate_bps, 4_000);
    assert!(alpha_overall.cache_savings_bps > 0);
}

#[test]
fn hybrid_sub_hour_time_range_queries_match_exact_boundaries() {
    let store = StatsStore::open_in_memory().unwrap();
    let custom_pricing = ModelPricing::new(2.0, 8.0, 0.2, 2.5);

    // Place 4 turns across 3 consecutive hours:
    // H0 + 10m (excluded), H0 + 45m (included via left raw slice),
    // H1 + 20m (included via interior materialized hourly rollup),
    // H2 + 15m (included via right raw slice), H2 + 50m (excluded).
    let timestamps = [
        ("t-before", MONDAY_2026_06_15_MS + 10 * 60_000, 1_000),
        ("t-left", MONDAY_2026_06_15_MS + 45 * 60_000, 2_000),
        ("t-mid", MONDAY_2026_06_15_MS + HOUR_MS + 20 * 60_000, 4_000),
        (
            "t-right",
            MONDAY_2026_06_15_MS + 2 * HOUR_MS + 15 * 60_000,
            8_000,
        ),
        (
            "t-after",
            MONDAY_2026_06_15_MS + 2 * HOUR_MS + 50 * 60_000,
            16_000,
        ),
    ];

    for (rec_id, ts_ms, input_toks) in timestamps {
        let mut rec = sample_turn(
            42,
            rec_id,
            "/work/range",
            "openai",
            "custom-priced",
            ts_ms,
            TokenUsage {
                input_tokens: input_toks,
                output_tokens: 100,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
        );
        rec.apply_pricing(&custom_pricing).unwrap();
        store.record_turn(&rec).unwrap();
    }
    store.refresh_rollups().unwrap();

    let window_filter = StatsFilter {
        time_range: TimeRange::Between {
            start_unix_ms: MONDAY_2026_06_15_MS + 30 * 60_000,
            end_unix_ms: MONDAY_2026_06_15_MS + 2 * HOUR_MS + 30 * 60_000,
        },
        ..StatsFilter::default()
    };

    let windowed = store.query_overall(&window_filter).unwrap();
    assert_eq!(windowed.turn_count, 3);
    assert_eq!(windowed.input_tokens, 2_000 + 4_000 + 8_000);
    assert_eq!(windowed.output_tokens, 300);

    // Inverted range must fail closed.
    let bad_filter = StatsFilter {
        time_range: TimeRange::Between {
            start_unix_ms: 500,
            end_unix_ms: 400,
        },
        ..StatsFilter::default()
    };
    assert!(matches!(
        store.query_overall(&bad_filter),
        Err(StatsError::InvalidInput {
            field: "time_range",
            ..
        })
    ));
}

#[test]
fn aggregates_reported_missing_and_normalized_aiu_with_exact_usd_conversion() {
    let policy = AiuNormalizationPolicy {
        micro_usd_per_aiu: 10_000, // $0.01 = 1.0 AIU
        ..AiuNormalizationPolicy::default()
    };
    let store = StatsStore::open_in_memory_with_policy(policy).unwrap();

    // 1. Priced turn ($0.05 = 50_000 micro-USD => 5.0 normalized AIU), no server-reported AIU.
    let mut priced = sample_turn(
        1,
        "priced-turn",
        "/work/aiu",
        "openai",
        "custom-usd",
        MONDAY_2026_06_15_MS,
        TokenUsage {
            input_tokens: 10_000,
            output_tokens: 0,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    priced
        .apply_pricing(&ModelPricing::new(5.0, 0.0, 0.0, 0.0))
        .unwrap();

    // 2. Server-reported AIU turn (1.25 credits = 1_250_000_000 nano-AIU).
    let mut copilot_reported = sample_turn(
        1,
        "copilot-reported",
        "/work/aiu",
        "copilot",
        "subscription-only-model",
        MONDAY_2026_06_15_MS + 1_000,
        TokenUsage {
            input_tokens: 5_000,
            output_tokens: 1_000,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    copilot_reported.aiu = AiuReport::Reported {
        nano_aiu: 1_250_000_000,
    };

    // 3. Server-reported missing billing frame turn (unpriced -> token-weighted fallback normalized AIU).
    let mut copilot_missing = sample_turn(
        1,
        "copilot-missing",
        "/work/aiu",
        "github-copilot",
        "subscription-only-model",
        MONDAY_2026_06_15_MS + 2_000,
        TokenUsage {
            input_tokens: 10_000,
            output_tokens: 2_500,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    copilot_missing.aiu = AiuReport::MissingBillingFrame;

    store
        .record_turns(&[priced, copilot_reported, copilot_missing])
        .unwrap();

    let overall = store.query_overall(&StatsFilter::default()).unwrap();
    assert_eq!(overall.cost.total_micro_usd, 50_000);
    assert_eq!(format_micro_usd(overall.cost.total_micro_usd, 4), "$0.0500");
    assert_eq!(overall.unpriced_turns, 2);

    // Reported AIU tracks exact server frames and appends `+` because one frame was missing.
    assert_eq!(overall.aiu.reported_nano_aiu, 1_250_000_000);
    assert_eq!(overall.aiu.reported_turns, 1);
    assert_eq!(overall.aiu.missing_billing_frame_turns, 1);
    assert_eq!(overall.aiu.format_reported(2), "1.25+");

    // Normalized AIU = 5.0 (from $0.05) + 1.25 (reported) + 2.0 (10k in @ 100/M + 2.5k out @ 400/M) = 8.25 AIU.
    let expected_normalized = 5 * NANO_AIU_PER_AIU + 1_250_000_000 + 2 * NANO_AIU_PER_AIU;
    assert_eq!(overall.aiu.normalized_nano_aiu, expected_normalized);
    assert_eq!(format_nano_aiu(overall.aiu.normalized_nano_aiu, 2), "8.25");

    // Provider alias `"copilot"` canonicalized onto `"github-copilot"`.
    let by_provider = store.query_by_provider(&StatsFilter::default()).unwrap();
    assert_eq!(by_provider.len(), 2);
    assert!(
        by_provider
            .iter()
            .any(|row| row.provider.as_str() == "github-copilot" && row.usage.turn_count == 2)
    );
}

#[test]
fn queries_daily_weekly_and_monthly_time_series_across_leap_year_boundaries() {
    let store = StatsStore::open_in_memory().unwrap();
    // 2024-02-29 12:00:00Z (Thursday, leap day!) = 19782 days since epoch + 12h.
    let feb_29_2024_ms = 19_782 * DAY_MS + 12 * HOUR_MS;
    // 2024-03-01 12:00:00Z (Friday, same ISO week starting 2024-02-26, next month 2024-03).
    let mar_01_2024_ms = 19_783 * DAY_MS + 12 * HOUR_MS;
    // 2024-03-04 09:00:00Z (Monday, next ISO week starting 2024-03-04, same month 2024-03).
    let mar_04_2024_ms = 19_786 * DAY_MS + 9 * HOUR_MS;

    let turns = [
        sample_turn(
            7,
            "leap-1",
            "/work/cal",
            "ollama",
            "local-model",
            feb_29_2024_ms,
            TokenUsage {
                input_tokens: 1_000,
                output_tokens: 200,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
        ),
        sample_turn(
            7,
            "leap-2",
            "/work/cal",
            "ollama",
            "local-model",
            mar_01_2024_ms,
            TokenUsage {
                input_tokens: 2_000,
                output_tokens: 400,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
        ),
        sample_turn(
            7,
            "leap-3",
            "/work/cal",
            "ollama",
            "local-model",
            mar_04_2024_ms,
            TokenUsage {
                input_tokens: 3_000,
                output_tokens: 600,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
        ),
    ];
    store.record_turns(&turns).unwrap();

    let daily = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Daily)
        .unwrap();
    let daily_labels: Vec<&str> = daily.iter().map(|pt| pt.label.as_str()).collect();
    assert_eq!(daily_labels, vec!["2024-02-29", "2024-03-01", "2024-03-04"]);

    let weekly = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Weekly)
        .unwrap();
    let weekly_labels: Vec<&str> = weekly.iter().map(|pt| pt.label.as_str()).collect();
    assert_eq!(weekly_labels, vec!["2024-02-26", "2024-03-04"]);
    assert_eq!(weekly[0].usage.turn_count, 2);
    assert_eq!(weekly[1].usage.turn_count, 1);

    let monthly = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Monthly)
        .unwrap();
    let monthly_labels: Vec<&str> = monthly.iter().map(|pt| pt.label.as_str()).collect();
    assert_eq!(monthly_labels, vec!["2024-02", "2024-03"]);
    assert_eq!(monthly[0].usage.turn_count, 1);
    assert_eq!(monthly[1].usage.turn_count, 2);
}

#[test]
fn aggregates_tool_calls_session_rollups_and_terminal_summary() {
    let store = StatsStore::open_in_memory().unwrap();
    let turn = sample_turn(
        99,
        "turn-1",
        "/work/tools",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS,
        TokenUsage {
            input_tokens: 4_000,
            output_tokens: 500,
            cached_input_tokens: 1_000,
            reasoning_tokens: 0,
        },
    );
    store.record_turn(&turn).unwrap();

    let calls = [
        ToolCallRecord {
            call_id: LogicalCallId::new(1),
            session_id: SessionId::new(99),
            turn_id: TurnId::new(1),
            record_id: StatsRecordId::new("turn-1").unwrap(),
            project: ProjectKey::new("/work/tools").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("read").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + 100,
            duration_ms: 40,
            args_bytes: 120,
            result_bytes: 4_096,
            succeeded: true,
            error_code: None,
        },
        ToolCallRecord {
            call_id: LogicalCallId::new(2),
            session_id: SessionId::new(99),
            turn_id: TurnId::new(1),
            record_id: StatsRecordId::new("turn-1").unwrap(),
            project: ProjectKey::new("/work/tools").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("bash").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + 200,
            duration_ms: 350,
            args_bytes: 90,
            result_bytes: 1_024,
            succeeded: false,
            error_code: Some("exit_1".to_owned()),
        },
        ToolCallRecord {
            call_id: LogicalCallId::new(3),
            session_id: SessionId::new(99),
            turn_id: TurnId::new(1),
            record_id: StatsRecordId::new("turn-1").unwrap(),
            project: ProjectKey::new("/work/tools").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("bash").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + 600,
            duration_ms: 150,
            args_bytes: 60,
            result_bytes: 512,
            succeeded: true,
            error_code: None,
        },
    ];
    store.record_tool_calls(&calls).unwrap();

    let tools = store.query_by_tool(&StatsFilter::default()).unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0].tool_name.as_str(), "bash");
    assert_eq!(tools[0].call_count, 2);
    assert_eq!(tools[0].error_count, 1);
    assert_eq!(tools[0].error_rate_bps, 5_000);
    assert_eq!(tools[0].avg_duration_ms, 250);
    assert_eq!(tools[0].max_duration_ms, 350);

    let session = store
        .query_session(SessionId::new(99))
        .unwrap()
        .expect("session rollup should exist");
    assert_eq!(session.turn_count, 1);
    assert_eq!(session.tool_call_count, 3);
    assert_eq!(session.tool_error_count, 1);
    assert_eq!(session.total_tool_duration_ms, 540);

    let snapshot = store
        .build_dashboard_snapshot(&StatsFilter::default(), TimeGranularity::Daily, 20)
        .unwrap();
    let summary_text = format_stats_summary_text(&snapshot);
    assert!(summary_text.contains("OMS Usage Summary"));
    assert!(summary_text.contains("bash"));
    assert!(summary_text.contains("gpt-4o"));
}

#[test]
fn file_backed_store_enforces_private_permissions_and_releases_handles_before_cleanup() {
    let temp = TempDir::new().unwrap();
    let private_dir = temp.path().join("private-stats");
    let db_path = private_dir.join("stats.db");

    {
        let store = StatsStore::open(&db_path).unwrap();
        let turn = sample_turn(
            5,
            "persisted-1",
            "/work/persisted",
            "openai",
            "gpt-4o",
            MONDAY_2026_06_15_MS,
            TokenUsage {
                input_tokens: 2_500,
                output_tokens: 500,
                cached_input_tokens: 500,
                reasoning_tokens: 0,
            },
        );
        store.record_turn(&turn).unwrap();
        store.refresh_rollups().unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&private_dir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let file_mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }

        // Explicitly close SQLite connection so Windows can remove the directory immediately.
        store.close().unwrap();

        // Subsequent operations after explicit close fail closed cleanly.
        assert!(matches!(
            store.query_overall(&StatsFilter::default()),
            Err(StatsError::Storage(_))
        ));
    }

    // Re-open to verify WAL durability across restart, then drop cleanly before remove_dir_all.
    {
        let reopened = StatsStore::open(&db_path).unwrap();
        let overall = reopened.query_overall(&StatsFilter::default()).unwrap();
        assert_eq!(overall.turn_count, 1);
        assert_eq!(overall.input_tokens, 2_500);
        reopened.close().unwrap();
    }

    // Explicitly verify directory deletion succeeds once SQLite handles are closed/dropped.
    std::fs::remove_dir_all(&private_dir).unwrap();
    assert!(!private_dir.exists());
}

#[cfg(unix)]
#[test]
fn open_refuses_symlinked_database_file_and_parent_directory() {
    use std::os::unix::fs::symlink;

    let temp = TempDir::new().unwrap();
    let real_file = temp.path().join("real.db");
    std::fs::write(&real_file, b"").unwrap();
    let linked_file = temp.path().join("linked.db");
    symlink(&real_file, &linked_file).unwrap();

    assert!(matches!(
        StatsStore::open(&linked_file),
        Err(StatsError::SecurityBoundary(_))
    ));

    let real_dir = temp.path().join("real-dir");
    std::fs::create_dir(&real_dir).unwrap();
    let linked_dir = temp.path().join("linked-dir");
    symlink(&real_dir, &linked_dir).unwrap();

    assert!(matches!(
        StatsStore::open(linked_dir.join("stats.db")),
        Err(StatsError::SecurityBoundary(_))
    ));
}

#[test]
fn rejects_invalid_ttft_exceeding_duration_and_invalid_typed_identifiers() {
    let store = StatsStore::open_in_memory().unwrap();
    let mut bad_turn = sample_turn(
        1,
        "bad-ttft",
        "/work/valid",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS,
        TokenUsage::default(),
    );
    bad_turn.duration_ms = Some(100);
    bad_turn.ttft_ms = Some(150);

    assert!(matches!(
        store.record_turn(&bad_turn),
        Err(StatsError::InvalidInput {
            field: "ttft_ms",
            ..
        })
    ));

    assert!(StatsRecordId::new("").is_err());
    assert!(StatsRecordId::new(" leading").is_err());
    assert!(StatsRecordId::new("nul\0byte").is_err());
    assert!(StatsRecordId::new("a".repeat(300)).is_err());
    assert!(ProjectKey::new("bad\nnewline").is_err());
    assert!(ProviderKey::new("\t").is_err());
}

#[test]
fn upserting_turn_across_hours_clears_old_rollup_bucket_and_tracks_negative_cache_savings() {
    let store = StatsStore::open_in_memory().unwrap();
    let pricing = ModelPricing::new(3.0, 15.0, 0.3, 3.75);

    // Turn with heavy cache write and zero cache read => negative prompt cache savings!
    let mut turn = sample_turn(
        33,
        "movable-turn",
        "/work/cache",
        "anthropic",
        "custom-claude",
        MONDAY_2026_06_15_MS + 10 * 60_000,
        TokenUsage {
            input_tokens: 1_000,
            output_tokens: 100,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    turn.cache_write_tokens = 10_000;
    turn.apply_pricing(&pricing).unwrap();
    store.record_turn(&turn).unwrap();

    let first_series = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Hourly)
        .unwrap();
    assert_eq!(first_series.len(), 1);
    assert_eq!(first_series[0].bucket_start_unix_ms, MONDAY_2026_06_15_MS);
    assert!(
        first_series[0].usage.cache_savings_bps < 0,
        "cache writes with zero cache reads should produce negative cache savings"
    );

    // Move the same `(session_id, record_id)` into the next hour; old hour bucket must vanish.
    turn.timestamp_unix_ms = MONDAY_2026_06_15_MS + HOUR_MS + 5 * 60_000;
    store.record_turn(&turn).unwrap();

    let moved_series = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Hourly)
        .unwrap();
    assert_eq!(moved_series.len(), 1);
    assert_eq!(
        moved_series[0].bucket_start_unix_ms,
        MONDAY_2026_06_15_MS + HOUR_MS
    );
    assert_eq!(moved_series[0].usage.turn_count, 1);

    // Provider-filtered session listing returns only matching sessions.
    let anthropic_sessions = store
        .query_sessions(
            &StatsFilter {
                provider: Some(ProviderKey::new("anthropic").unwrap()),
                ..StatsFilter::default()
            },
            10,
        )
        .unwrap();
    assert_eq!(anthropic_sessions.len(), 1);

    let openai_sessions = store
        .query_sessions(
            &StatsFilter {
                provider: Some(ProviderKey::new("openai").unwrap()),
                ..StatsFilter::default()
            },
            10,
        )
        .unwrap();
    assert_eq!(openai_sessions.len(), 0);
}

#[test]
fn redacts_secrets_in_auth_headers_urls_and_api_keys_without_mangling_normal_text() {
    use oms_stats::{REDACTED_MARKER, redact_secrets};

    let sensitive = concat!(
        "GET https://alice:s3cr3tpass@api.example.com/v1 ",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig ",
        "api_key=my_super_secret_val ",
        "sk-ant-api03-abcdefghijklmnopqrstuv ",
        "ghp_1234567890abcdefghijklmnop ",
        "token_count=42 ok"
    );
    let redacted = redact_secrets(sensitive);
    assert!(!redacted.contains("s3cr3tpass"));
    assert!(!redacted.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(!redacted.contains("my_super_secret_val"));
    assert!(!redacted.contains("sk-ant-api03-abcdefghijklmnopqrstuv"));
    assert!(!redacted.contains("ghp_1234567890abcdefghijklmnop"));
    assert!(redacted.contains(REDACTED_MARKER));
    assert!(redacted.contains("token_count=42 ok"));
}

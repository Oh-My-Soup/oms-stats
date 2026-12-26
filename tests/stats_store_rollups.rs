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
        .find(|mdl| {
            mdl.provider == "anthropic"
                && mdl
                    .pricing
                    .as_ref()
                    .is_some_and(|pricing| !pricing.is_zero_cost())
        })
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

#[test]
fn redacts_non_bearer_auth_schemes_prefixed_env_vars_headers_cookies_and_json_tokens() {
    use oms_stats::{REDACTED_MARKER, redact_secrets};

    let samples = [
        (
            "Authorization: Token mysecret1234",
            "Authorization: Token [REDACTED]",
            "mysecret1234",
        ),
        (
            "Authorization: ApiKey mysecret1234",
            "Authorization: ApiKey [REDACTED]",
            "mysecret1234",
        ),
        (
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20260101/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-date, Signature=deadbeef1234567890abcdef",
            "Authorization: AWS4-HMAC-SHA256 [REDACTED]",
            "deadbeef1234567890abcdef",
        ),
        (
            r#"Authorization: Digest username="Mufasa", realm="test realm", nonce="dcd98b71", response="6629fae49393""#,
            "Authorization: Digest [REDACTED]",
            "6629fae49393",
        ),
        (
            "Authorization: CustomScheme supersecret9876",
            "Authorization: [REDACTED]",
            "supersecret9876",
        ),
        (
            "Authorization: Bearer   spaced_secret_value",
            "Authorization: Bearer   [REDACTED]",
            "spaced_secret_value",
        ),
        (
            "OPENAI_API_KEY=rawsecret",
            "OPENAI_API_KEY=[REDACTED]",
            "rawsecret",
        ),
        ("DB_PASSWORD=hunter2", "DB_PASSWORD=[REDACTED]", "hunter2"),
        (
            "Proxy-Authorization: secretval",
            "Proxy-Authorization: [REDACTED]",
            "secretval",
        ),
        (
            "Proxy-Authorization: Basic dXNlcjpwYXNz",
            "Proxy-Authorization: Basic [REDACTED]",
            "dXNlcjpwYXNz",
        ),
        (
            "X-Auth-Token: headersecret99",
            "X-Auth-Token: [REDACTED]",
            "headersecret99",
        ),
        (
            "foo-sk-ant-api03-abcdefghijklmnop",
            "foo-[REDACTED]",
            "abcdefghijklmnop",
        ),
        (
            "env_sk-proj-1234567890abcdef",
            "env_[REDACTED]",
            "1234567890abcdef",
        ),
        (
            r#"{"token": "json_secret_value", "token_count": 42}"#,
            r#"{"token": "[REDACTED]", "token_count": 42}"#,
            "json_secret_value",
        ),
        (
            r#"{"Authorization": "Digest username=\"Mufasa\", response=\"6629fae4\""}"#,
            r#"{"Authorization": "Digest [REDACTED]"}"#,
            "6629fae4",
        ),
        (
            "Cookie: a=1; session_id=cookie_secret_999; theme=dark",
            "Cookie: [REDACTED]",
            "cookie_secret_999",
        ),
        (
            "Set-Cookie: sid=setcookie_secret_888; Path=/; HttpOnly",
            "Set-Cookie: [REDACTED]",
            "setcookie_secret_888",
        ),
    ];

    for (raw, expected, secret) in samples {
        let redacted = redact_secrets(raw);
        assert_eq!(redacted, expected, "unexpected redaction for `{raw}`");
        assert!(
            !redacted.contains(secret),
            "secret `{secret}` leaked in `{redacted}`"
        );
        assert!(redacted.contains(REDACTED_MARKER));
        // Redaction must be idempotent.
        assert_eq!(
            redact_secrets(&redacted),
            redacted,
            "redaction was not idempotent for `{raw}`"
        );
    }

    // Ordinary prose and identifiers must remain uncorrupted.
    let benign =
        "non-basic authentication task-1234567890abcdef token_count=42 input_tokens: 10000 sk-test";
    assert_eq!(redact_secrets(benign), benign);
}

#[test]
fn tool_queries_and_dashboard_snapshot_honor_agent_role_filter() {
    let store = StatsStore::open_in_memory().unwrap();

    let mut main_turn = sample_turn(
        50,
        "turn-main",
        "/work/roles",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS + 10 * 60_000,
        TokenUsage {
            input_tokens: 2_000,
            output_tokens: 200,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    main_turn.agent_role = AgentRole::Main;

    let mut sub_turn = sample_turn(
        50,
        "turn-sub",
        "/work/roles",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS + HOUR_MS + 10 * 60_000,
        TokenUsage {
            input_tokens: 1_500,
            output_tokens: 150,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    sub_turn.agent_role = AgentRole::Subagent;

    let mut advisor_turn = sample_turn(
        51,
        "turn-adv",
        "/work/roles",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS + 2 * HOUR_MS + 10 * 60_000,
        TokenUsage {
            input_tokens: 1_000,
            output_tokens: 100,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    advisor_turn.agent_role = AgentRole::Advisor;

    store
        .record_turns(&[main_turn, sub_turn, advisor_turn])
        .unwrap();

    let calls = [
        ToolCallRecord {
            call_id: LogicalCallId::new(1),
            session_id: SessionId::new(50),
            turn_id: TurnId::new(1),
            record_id: StatsRecordId::new("turn-main").unwrap(),
            project: ProjectKey::new("/work/roles").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("bash").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + 10 * 60_000 + 50,
            duration_ms: 200,
            args_bytes: 50,
            result_bytes: 500,
            succeeded: true,
            error_code: None,
        },
        ToolCallRecord {
            call_id: LogicalCallId::new(2),
            session_id: SessionId::new(50),
            turn_id: TurnId::new(1),
            record_id: StatsRecordId::new("turn-main").unwrap(),
            project: ProjectKey::new("/work/roles").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("read").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + 10 * 60_000 + 100,
            duration_ms: 30,
            args_bytes: 20,
            result_bytes: 400,
            succeeded: true,
            error_code: None,
        },
        ToolCallRecord {
            call_id: LogicalCallId::new(3),
            session_id: SessionId::new(50),
            turn_id: TurnId::new(2),
            record_id: StatsRecordId::new("turn-sub").unwrap(),
            project: ProjectKey::new("/work/roles").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("grep").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + HOUR_MS + 10 * 60_000 + 50,
            duration_ms: 80,
            args_bytes: 40,
            result_bytes: 600,
            succeeded: true,
            error_code: None,
        },
        ToolCallRecord {
            call_id: LogicalCallId::new(4),
            session_id: SessionId::new(50),
            turn_id: TurnId::new(2),
            record_id: StatsRecordId::new("turn-sub").unwrap(),
            project: ProjectKey::new("/work/roles").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("read").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + HOUR_MS + 10 * 60_000 + 100,
            duration_ms: 45,
            args_bytes: 25,
            result_bytes: 300,
            succeeded: false,
            error_code: Some("not_found".to_owned()),
        },
        ToolCallRecord {
            call_id: LogicalCallId::new(1),
            session_id: SessionId::new(51),
            turn_id: TurnId::new(1),
            record_id: StatsRecordId::new("turn-adv").unwrap(),
            project: ProjectKey::new("/work/roles").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new("gpt-4o").unwrap(),
            tool_name: ToolName::new("inspect").unwrap(),
            timestamp_unix_ms: MONDAY_2026_06_15_MS + 2 * HOUR_MS + 10 * 60_000 + 50,
            duration_ms: 60,
            args_bytes: 30,
            result_bytes: 200,
            succeeded: true,
            error_code: None,
        },
    ];
    store.record_tool_calls(&calls).unwrap();
    store.refresh_rollups().unwrap();

    // Unfiltered returns all 4 distinct tools (read has 2 calls across main + subagent).
    let all_tools = store.query_by_tool(&StatsFilter::default()).unwrap();
    assert_eq!(all_tools.len(), 4);
    assert_eq!(
        all_tools
            .iter()
            .find(|row| row.tool_name.as_str() == "read")
            .unwrap()
            .call_count,
        2
    );

    // Filtering by Subagent returns ONLY grep (1) and subagent's read (1, error_count 1).
    let sub_filter = StatsFilter {
        agent_role: Some(AgentRole::Subagent),
        ..StatsFilter::default()
    };
    let sub_tools = store.query_by_tool(&sub_filter).unwrap();
    let sub_names: Vec<&str> = sub_tools.iter().map(|row| row.tool_name.as_str()).collect();
    assert_eq!(sub_names, vec!["grep", "read"]);
    assert_eq!(sub_tools[0].call_count, 1);
    assert_eq!(sub_tools[1].call_count, 1);
    assert_eq!(sub_tools[1].error_count, 1);

    // DashboardSnapshot.by_tool honors the same agent_role filter.
    let sub_snapshot = store
        .build_dashboard_snapshot(&sub_filter, TimeGranularity::Daily, 10)
        .unwrap();
    assert_eq!(sub_snapshot.by_tool, sub_tools);
    assert_eq!(sub_snapshot.overall.turn_count, 1);

    // Filtering by Main returns ONLY bash (1) and main's read (1, error_count 0).
    let main_tools = store
        .query_by_tool(&StatsFilter {
            agent_role: Some(AgentRole::Main),
            ..StatsFilter::default()
        })
        .unwrap();
    let main_names: Vec<&str> = main_tools
        .iter()
        .map(|row| row.tool_name.as_str())
        .collect();
    assert_eq!(main_names, vec!["bash", "read"]);
    assert_eq!(main_tools[1].error_count, 0);

    // Filtering by SideChannel returns empty.
    let side_tools = store
        .query_by_tool(&StatsFilter {
            agent_role: Some(AgentRole::SideChannel),
            ..StatsFilter::default()
        })
        .unwrap();
    assert_eq!(side_tools.len(), 0);
}

#[test]
fn explicit_cost_with_cache_charges_and_no_uncached_baseline_avoids_spurious_negative_savings() {
    use oms_model_catalog::CostBreakdown;

    let store = StatsStore::open_in_memory().unwrap();
    let mut turn_implicit = sample_turn(
        60,
        "explicit-cost-no-baseline",
        "/work/billing",
        "anthropic",
        "custom-enterprise",
        MONDAY_2026_06_15_MS,
        TokenUsage {
            input_tokens: 100_000,
            output_tokens: 2_000,
            cached_input_tokens: 80_000,
            reasoning_tokens: 0,
        },
    );
    turn_implicit.cache_write_tokens = 10_000;
    turn_implicit.cost = Some(CostBreakdown {
        input_micro_usd: 100,
        output_micro_usd: 200,
        cache_read_micro_usd: 50,
        cache_write_micro_usd: 25,
        total_micro_usd: 375,
        long_context_applied: false,
    });
    turn_implicit.uncached_input_cost_micro_usd = None;

    store.record_turn(&turn_implicit).unwrap();

    let overall = store.query_overall(&StatsFilter::default()).unwrap();
    assert_eq!(overall.cost.total_micro_usd, 375);
    assert_eq!(overall.uncached_input_cost_micro_usd, 175);
    assert_eq!(overall.cache_savings_bps, 0);

    // When an explicit uncached baseline IS provided, exact cache savings are computed.
    let mut turn_explicit = sample_turn(
        61,
        "explicit-cost-with-baseline",
        "/work/billing",
        "anthropic",
        "custom-enterprise",
        MONDAY_2026_06_15_MS + 1_000,
        TokenUsage {
            input_tokens: 100_000,
            output_tokens: 2_000,
            cached_input_tokens: 80_000,
            reasoning_tokens: 0,
        },
    );
    turn_explicit.cost = Some(CostBreakdown {
        input_micro_usd: 100,
        output_micro_usd: 200,
        cache_read_micro_usd: 50,
        cache_write_micro_usd: 25,
        total_micro_usd: 375,
        long_context_applied: false,
    });
    turn_explicit.uncached_input_cost_micro_usd = Some(500);
    store.record_turn(&turn_explicit).unwrap();

    let explicit_only = store
        .query_overall(&StatsFilter {
            session_id: Some(SessionId::new(61)),
            ..StatsFilter::default()
        })
        .unwrap();
    assert_eq!(explicit_only.cache_savings_bps, 6_500);
}

#[test]
fn concurrent_writers_and_hybrid_range_readers_observe_consistent_snapshots() {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        thread,
    };

    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("concurrent-stats").join("stats.db");
    let store = StatsStore::open(&db_path).unwrap();

    let make_triplet = |batch_idx: u64| -> [TurnUsageRecord; 3] {
        let usage = TokenUsage {
            input_tokens: 1_000,
            output_tokens: 100,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        };
        [
            sample_turn(
                100,
                &format!("left-{batch_idx}"),
                "/work/conc",
                "ollama",
                "local-free",
                MONDAY_2026_06_15_MS + 45 * 60_000,
                usage,
            ),
            sample_turn(
                100,
                &format!("mid-{batch_idx}"),
                "/work/conc",
                "ollama",
                "local-free",
                MONDAY_2026_06_15_MS + HOUR_MS + 20 * 60_000,
                usage,
            ),
            sample_turn(
                100,
                &format!("right-{batch_idx}"),
                "/work/conc",
                "ollama",
                "local-free",
                MONDAY_2026_06_15_MS + 2 * HOUR_MS + 15 * 60_000,
                usage,
            ),
        ]
    };

    // Seed batch 0 and materialize initial rollups.
    store.record_turns(&make_triplet(0)).unwrap();
    store.refresh_rollups().unwrap();

    // Hybrid query spans left raw boundary (H0+30m..H1), interior rollup (H1..H2), and right raw
    // boundary (H2..H2+30m).
    let hybrid_filter = StatsFilter {
        time_range: TimeRange::Between {
            start_unix_ms: MONDAY_2026_06_15_MS + 30 * 60_000,
            end_unix_ms: MONDAY_2026_06_15_MS + 2 * HOUR_MS + 30 * 60_000,
        },
        ..StatsFilter::default()
    };

    let done = Arc::new(AtomicBool::new(false));
    let writer_store = store.clone();
    let writer_done = Arc::clone(&done);
    let writer = thread::spawn(move || {
        for batch_idx in 1_u64..=40 {
            writer_store.record_turns(&make_triplet(batch_idx)).unwrap();
        }
        writer_done.store(true, Ordering::Release);
    });

    let mut reads = 0_u64;
    while !done.load(Ordering::Acquire) || reads < 10 {
        let overall = store.query_overall(&hybrid_filter).unwrap();
        assert_eq!(
            overall.turn_count % 3,
            0,
            "hybrid overall query observed torn snapshot: {overall:?}"
        );
        assert_eq!(overall.input_tokens, u128::from(overall.turn_count) * 1_000);

        let snap = store
            .build_dashboard_snapshot(&hybrid_filter, TimeGranularity::Hourly, 5)
            .unwrap();
        assert_eq!(snap.overall.turn_count % 3, 0);
        assert_eq!(snap.time_series.len(), 3);
        let expected_per_hour = snap.overall.turn_count / 3;
        for bucket in &snap.time_series {
            assert_eq!(
                bucket.usage.turn_count, expected_per_hour,
                "hybrid time series observed inconsistent bucket counts: {:?}",
                snap.time_series
            );
        }
        reads += 1;
    }

    writer.join().unwrap();

    let final_overall = store.query_overall(&hybrid_filter).unwrap();
    assert_eq!(final_overall.turn_count, 41 * 3);
    assert_eq!(final_overall.input_tokens, 41 * 3 * 1_000);

    // Release SQLite handles cleanly before TempDir drops (Windows safety).
    store.close().unwrap();
}

#[cfg(unix)]
#[test]
fn open_refuses_symlinked_and_non_regular_sidecars_non_regular_db_and_stat_errors() {
    use std::{
        os::unix::fs::{PermissionsExt, symlink},
        path::Path,
        process::Command,
    };

    let temp = TempDir::new().unwrap();

    // Pre-existing symlinked -wal, -shm, and -journal sidecars (both pointing to a real file and
    // dangling) must be rejected before SQLite opens the DB, leaving target files untouched.
    let target = temp.path().join("outside-target.txt");
    std::fs::write(&target, b"untouched").unwrap();
    for suffix in ["-wal", "-shm", "-journal"] {
        let dir = temp.path().join(format!("sym-existing{suffix}"));
        std::fs::create_dir(&dir).unwrap();
        let db_path = dir.join("stats.db");
        let mut sidecar = db_path.as_os_str().to_os_string();
        sidecar.push(suffix);
        symlink(&target, Path::new(&sidecar)).unwrap();

        assert!(
            matches!(
                StatsStore::open(&db_path),
                Err(StatsError::SecurityBoundary(_))
            ),
            "expected SecurityBoundary for symlinked {suffix}"
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"untouched");

        let dangling_dir = temp.path().join(format!("sym-dangling{suffix}"));
        std::fs::create_dir(&dangling_dir).unwrap();
        let dangling_db = dangling_dir.join("stats.db");
        let dangling_target = temp.path().join(format!("never-created{suffix}"));
        let mut dangling_sidecar = dangling_db.as_os_str().to_os_string();
        dangling_sidecar.push(suffix);
        symlink(&dangling_target, Path::new(&dangling_sidecar)).unwrap();

        assert!(
            matches!(
                StatsStore::open(&dangling_db),
                Err(StatsError::SecurityBoundary(_))
            ),
            "expected SecurityBoundary for dangling symlinked {suffix}"
        );
        assert!(!dangling_target.exists());
    }

    // Non-regular DB paths (FIFO and character device) must fail closed without blocking.
    let db_fifo = temp.path().join("stats.fifo");
    let mkfifo_db = Command::new("mkfifo")
        .arg(&db_fifo)
        .status()
        .expect("mkfifo should be available on Unix");
    assert!(mkfifo_db.success());
    assert!(matches!(
        StatsStore::open(&db_fifo),
        Err(StatsError::InvalidInput {
            field: "db_path",
            ..
        })
    ));
    assert!(matches!(
        StatsStore::open(Path::new("/dev/null")),
        Err(StatsError::InvalidInput {
            field: "db_path",
            ..
        })
    ));

    // Pre-existing FIFO and directory sidecars must fail closed before SQLite touches them.
    for suffix in ["-wal", "-shm", "-journal"] {
        let fifo_dir = temp.path().join(format!("fifo-sidecar{suffix}"));
        std::fs::create_dir(&fifo_dir).unwrap();
        let fifo_db = fifo_dir.join("stats.db");
        let mut sidecar = fifo_db.as_os_str().to_os_string();
        sidecar.push(suffix);
        let mkfifo_sidecar = Command::new("mkfifo")
            .arg(Path::new(&sidecar))
            .status()
            .expect("mkfifo should be available on Unix");
        assert!(mkfifo_sidecar.success());

        assert!(
            matches!(
                StatsStore::open(&fifo_db),
                Err(StatsError::InvalidInput {
                    field: "db_path",
                    ..
                })
            ),
            "expected InvalidInput for FIFO {suffix}"
        );

        let dir_sidecar_parent = temp.path().join(format!("dir-sidecar{suffix}"));
        std::fs::create_dir(&dir_sidecar_parent).unwrap();
        let dir_db = dir_sidecar_parent.join("stats.db");
        let mut dir_sidecar = dir_db.as_os_str().to_os_string();
        dir_sidecar.push(suffix);
        std::fs::create_dir(Path::new(&dir_sidecar)).unwrap();

        assert!(
            matches!(
                StatsStore::open(&dir_db),
                Err(StatsError::InvalidInput {
                    field: "db_path",
                    ..
                })
            ),
            "expected InvalidInput for directory {suffix}"
        );
    }

    // Non-NotFound stat error on DB path fails closed (non-root users cannot search a 0o000 dir).
    let blocked_dir = temp.path().join("blocked-dir");
    std::fs::create_dir(&blocked_dir).unwrap();
    let blocked_db = blocked_dir.join("stats.db");
    std::fs::set_permissions(&blocked_dir, std::fs::Permissions::from_mode(0o000)).unwrap();
    let stat_denied = std::fs::symlink_metadata(&blocked_db)
        .is_err_and(|err| err.kind() == std::io::ErrorKind::PermissionDenied);
    if stat_denied {
        assert!(matches!(
            StatsStore::open(&blocked_db),
            Err(StatsError::Io(_))
        ));
    }
    std::fs::set_permissions(&blocked_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn redacts_unquoted_credentials_containing_special_and_percent_encoded_characters() {
    use oms_stats::{REDACTED_MARKER, redact_secrets};

    let samples = [
        (
            "DB_PASSWORD=p@ssw0rd!2026",
            "DB_PASSWORD=[REDACTED]",
            &["p@ssw0rd", "ssw0rd", "2026"][..],
        ),
        (
            "password=my$ecret!99",
            "password=[REDACTED]",
            &["my$ecret", "ecret", "99"][..],
        ),
        (
            "https://api.example.com/v1?api_key=abc%2Fsecret%3Dvalue",
            "https://api.example.com/v1?api_key=[REDACTED]",
            &["abc%2F", "secret", "%3Dvalue"][..],
        ),
        (
            "https://api.example.com/v1?api_key=abc%2Fsecret%3Dvalue&page=2",
            "https://api.example.com/v1?api_key=[REDACTED]&page=2",
            &["abc%2F", "secret", "%3Dvalue"][..],
        ),
        (
            "api_key=abcd%2Fsecret",
            "api_key=[REDACTED]",
            &["abcd", "%2Fsecret", "secret"][..],
        ),
        (
            "token=a*b$c!d@e%20f ok",
            "token=[REDACTED] ok",
            &["a*b", "c!d", "e%20f"][..],
        ),
        (
            "Bearer ab%2Fcd@ef!123 done",
            "Bearer [REDACTED] done",
            &["ab%2F", "cd@ef", "123"][..],
        ),
    ];

    for (raw, expected, leaked_fragments) in samples {
        let redacted = redact_secrets(raw);
        assert_eq!(redacted, expected, "unexpected redaction for `{raw}`");
        assert!(redacted.contains(REDACTED_MARKER));
        for fragment in leaked_fragments {
            assert!(
                !redacted.contains(fragment),
                "secret fragment `{fragment}` leaked in `{redacted}`"
            );
        }
        assert_eq!(
            redact_secrets(&redacted),
            redacted,
            "redaction was not idempotent for `{raw}`"
        );
    }
}

#[test]
fn concurrent_open_on_fresh_database_initializes_schema_without_races() {
    use std::{
        sync::{Arc, Barrier},
        thread,
    };

    let temp = TempDir::new().unwrap();
    let db_path = temp.path().join("race-open").join("stats.db");
    let worker_count = 8_usize;
    let barrier = Arc::new(Barrier::new(worker_count));

    let mut handles = Vec::with_capacity(worker_count);
    for worker_idx in 0..worker_count {
        let path_clone = db_path.clone();
        let barrier_clone = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier_clone.wait();
            let store = StatsStore::open(&path_clone).unwrap();
            let turn = sample_turn(
                u64::try_from(worker_idx).unwrap() + 1,
                &format!("open-race-{worker_idx}"),
                "/work/open-race",
                "ollama",
                "local-model",
                MONDAY_2026_06_15_MS + u64::try_from(worker_idx).unwrap() * 1_000,
                TokenUsage {
                    input_tokens: 500,
                    output_tokens: 50,
                    cached_input_tokens: 0,
                    reasoning_tokens: 0,
                },
            );
            store.record_turn(&turn).unwrap();
            store.close().unwrap();
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let verifier = StatsStore::open(&db_path).unwrap();
    let overall = verifier.query_overall(&StatsFilter::default()).unwrap();
    assert_eq!(overall.turn_count, u64::try_from(worker_count).unwrap());
    verifier.close().unwrap();
}

#[test]
fn query_time_series_enforces_maximum_bucket_limit() {
    let store = StatsStore::open_in_memory().unwrap();
    let usage = TokenUsage {
        input_tokens: 100,
        output_tokens: 20,
        cached_input_tokens: 0,
        reasoning_tokens: 0,
    };

    // Populate 10_000 distinct hourly buckets (plus an extra turn inside an existing bucket).
    let mut first_batch = Vec::with_capacity(10_000);
    for hour_idx in 0_u64..10_000 {
        first_batch.push(sample_turn(
            1,
            &format!("ts-hour-{hour_idx}"),
            "/work/ts-cap",
            "ollama",
            "local-free",
            MONDAY_2026_06_15_MS + hour_idx * HOUR_MS,
            usage,
        ));
    }
    store.record_turns(&first_batch).unwrap();

    let same_bucket = sample_turn(
        1,
        "ts-hour-extra",
        "/work/ts-cap",
        "ollama",
        "local-free",
        MONDAY_2026_06_15_MS + 60_000,
        usage,
    );
    store.record_turn(&same_bucket).unwrap();

    let at_limit = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Hourly)
        .unwrap();
    assert_eq!(at_limit.len(), 10_000);

    // Adding one more distinct hour trips the bounded bucket limit for Hourly, while coarser
    // Daily granularity (~417 buckets) continues to succeed.
    let overflow_turn = sample_turn(
        1,
        "ts-hour-overflow",
        "/work/ts-cap",
        "ollama",
        "local-free",
        MONDAY_2026_06_15_MS + 10_000 * HOUR_MS,
        usage,
    );
    store.record_turn(&overflow_turn).unwrap();

    assert!(matches!(
        store.query_time_series(&StatsFilter::default(), TimeGranularity::Hourly),
        Err(StatsError::LimitExceeded {
            resource: "time_series_buckets",
            observed: 10_001,
            max: 10_000,
        })
    ));

    let daily = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Daily)
        .unwrap();
    assert!(!daily.is_empty() && daily.len() < 500);
}

#[test]
fn rejects_turn_when_cached_input_tokens_exceed_input_tokens() {
    let store = StatsStore::open_in_memory().unwrap();

    let valid_turn = sample_turn(
        200,
        "valid-uncached",
        "/work/cache-val",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS,
        TokenUsage {
            input_tokens: 1_000,
            output_tokens: 100,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    store.record_turn(&valid_turn).unwrap();

    let malformed_turn = sample_turn(
        200,
        "malformed-cached",
        "/work/cache-val",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS + 1_000,
        TokenUsage {
            input_tokens: 100,
            output_tokens: 50,
            cached_input_tokens: 500,
            reasoning_tokens: 0,
        },
    );
    assert!(matches!(
        malformed_turn.validate(),
        Err(StatsError::InvalidInput {
            field: "cached_input_tokens",
            ..
        })
    ));
    assert!(matches!(
        store.record_turn(&malformed_turn),
        Err(StatsError::InvalidInput {
            field: "cached_input_tokens",
            ..
        })
    ));

    // Rejected malformed turn must not inflate aggregated cache hit rate across other turns.
    let overall = store.query_overall(&StatsFilter::default()).unwrap();
    assert_eq!(overall.turn_count, 1);
    assert_eq!(overall.cache_hit_rate_bps, 0);

    // Exact boundary (cached_input_tokens == input_tokens) is accepted.
    let full_hit_turn = sample_turn(
        201,
        "full-cache-hit",
        "/work/cache-val",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS + 2_000,
        TokenUsage {
            input_tokens: 250,
            output_tokens: 50,
            cached_input_tokens: 250,
            reasoning_tokens: 0,
        },
    );
    store.record_turn(&full_hit_turn).unwrap();
    let hit_only = store
        .query_overall(&StatsFilter {
            session_id: Some(SessionId::new(201)),
            ..StatsFilter::default()
        })
        .unwrap();
    assert_eq!(hit_only.cache_hit_rate_bps, 10_000);
}

#[test]
fn query_sessions_constrains_provider_model_and_role_filters_to_time_range() {
    let store = StatsStore::open_in_memory().unwrap();
    let usage = TokenUsage {
        input_tokens: 1_000,
        output_tokens: 100,
        cached_input_tokens: 0,
        reasoning_tokens: 0,
    };

    // Single session spanning five days with distinct provider, model, and role on day zero vs
    // day four.
    let mut early_turn = sample_turn(
        777,
        "early-openai",
        "/work/sessions",
        "openai",
        "gpt-4o",
        MONDAY_2026_06_15_MS,
        usage,
    );
    early_turn.agent_role = AgentRole::Main;

    let mut late_turn = sample_turn(
        777,
        "late-anthropic",
        "/work/sessions",
        "anthropic",
        "claude-sonnet-4-5",
        MONDAY_2026_06_15_MS + 4 * DAY_MS,
        usage,
    );
    late_turn.agent_role = AgentRole::Subagent;

    store.record_turns(&[early_turn, late_turn]).unwrap();
    store.refresh_rollups().unwrap();

    let late_between = TimeRange::Between {
        start_unix_ms: MONDAY_2026_06_15_MS + 3 * DAY_MS,
        end_unix_ms: MONDAY_2026_06_15_MS + 5 * DAY_MS,
    };
    let late_since = TimeRange::Since {
        start_unix_ms: MONDAY_2026_06_15_MS + 3 * DAY_MS,
    };

    // Early turn's provider, model, and role must NOT match the late time window.
    for time_range in [late_between, late_since] {
        assert_eq!(
            store
                .query_sessions(
                    &StatsFilter {
                        time_range,
                        provider: Some(ProviderKey::new("openai").unwrap()),
                        ..StatsFilter::default()
                    },
                    10,
                )
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            store
                .query_sessions(
                    &StatsFilter {
                        time_range,
                        model: Some(ModelKey::new("gpt-4o").unwrap()),
                        ..StatsFilter::default()
                    },
                    10,
                )
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            store
                .query_sessions(
                    &StatsFilter {
                        time_range,
                        agent_role: Some(AgentRole::Main),
                        ..StatsFilter::default()
                    },
                    10,
                )
                .unwrap()
                .len(),
            0
        );

        // Late turn's provider, model, and role DO match the late time window.
        assert_eq!(
            store
                .query_sessions(
                    &StatsFilter {
                        time_range,
                        provider: Some(ProviderKey::new("anthropic").unwrap()),
                        ..StatsFilter::default()
                    },
                    10,
                )
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .query_sessions(
                    &StatsFilter {
                        time_range,
                        model: Some(ModelKey::new("claude-sonnet-4-5").unwrap()),
                        ..StatsFilter::default()
                    },
                    10,
                )
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .query_sessions(
                    &StatsFilter {
                        time_range,
                        agent_role: Some(AgentRole::Subagent),
                        ..StatsFilter::default()
                    },
                    10,
                )
                .unwrap()
                .len(),
            1
        );
    }

    // Gap window strictly between both turns matches neither provider.
    let gap_window = TimeRange::Between {
        start_unix_ms: MONDAY_2026_06_15_MS + DAY_MS,
        end_unix_ms: MONDAY_2026_06_15_MS + 2 * DAY_MS,
    };
    assert_eq!(
        store
            .query_sessions(
                &StatsFilter {
                    time_range: gap_window,
                    provider: Some(ProviderKey::new("openai").unwrap()),
                    ..StatsFilter::default()
                },
                10,
            )
            .unwrap()
            .len(),
        0
    );
    assert_eq!(
        store
            .query_sessions(
                &StatsFilter {
                    time_range: gap_window,
                    provider: Some(ProviderKey::new("anthropic").unwrap()),
                    ..StatsFilter::default()
                },
                10,
            )
            .unwrap()
            .len(),
        0
    );
}

#[test]
fn url_userinfo_redaction_stops_at_json_csv_html_and_markdown_delimiters() {
    use oms_stats::{REDACTED_MARKER, redact_secrets};

    // Slashless URL before a JSON quote must not consume the subsequent credentialed URL.
    let json_payload = r#"{"endpoint":"https://api.example.com","proxy":"https://alice:hunter2@proxy.internal/v1"}"#;
    let redacted_json = redact_secrets(json_payload);
    assert_eq!(
        redacted_json,
        r#"{"endpoint":"https://api.example.com","proxy":"https://[REDACTED]@proxy.internal/v1"}"#
    );
    assert!(!redacted_json.contains("hunter2"));
    assert_eq!(redact_secrets(&redacted_json), redacted_json);

    // Comma/semicolon/HTML/Markdown-delimited slashless URLs must neither bypass redaction of a
    // following URL nor corrupt an unrelated email address.
    let csv_pair = "https://api.example.com,https://bob:CsvSecret99@db.internal:5432/prod";
    let redacted_csv = redact_secrets(csv_pair);
    assert_eq!(
        redacted_csv,
        "https://api.example.com,https://[REDACTED]@db.internal:5432/prod"
    );
    assert!(!redacted_csv.contains("CsvSecret99"));
    assert_eq!(redact_secrets(&redacted_csv), redacted_csv);

    let url_and_email = "origin=https://api.example.com,contact=admin@example.com";
    assert_eq!(redact_secrets(url_and_email), url_and_email);

    let markdown_pair = "[docs](https://docs.example.com) `<https://svc:MdSecret88@[::1]:8443/v1>`";
    let redacted_md = redact_secrets(markdown_pair);
    assert!(!redacted_md.contains("MdSecret88"));
    assert!(redacted_md.contains(REDACTED_MARKER));
    assert!(redacted_md.contains("https://docs.example.com"));
    assert_eq!(redact_secrets(&redacted_md), redacted_md);
}

#[cfg(unix)]
#[test]
fn open_refuses_symlinked_ancestors_and_world_writable_non_shared_parent_directories() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let temp = TempDir::new().unwrap();
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir(&outside_dir).unwrap();
    let existing_sub = outside_dir.join("existing-sub");
    std::fs::create_dir(&existing_sub).unwrap();

    let linked_ancestor = temp.path().join("linked-ancestor");
    symlink(&outside_dir, &linked_ancestor).unwrap();

    // Missing nested child beneath a symlinked ancestor must fail closed without creating dirs.
    let missing_nested = linked_ancestor.join("new-sub").join("stats.db");
    assert!(matches!(
        StatsStore::open(&missing_nested),
        Err(StatsError::SecurityBoundary(_))
    ));
    assert!(!outside_dir.join("new-sub").exists());

    // Existing subdirectory beneath a symlinked ancestor must also fail closed.
    let existing_nested = linked_ancestor.join("existing-sub").join("stats.db");
    assert!(matches!(
        StatsStore::open(&existing_nested),
        Err(StatsError::SecurityBoundary(_))
    ));
    assert!(!existing_sub.join("stats.db").exists());

    // World-writable non-shared existing parent directory fails closed.
    let world_writable = temp.path().join("world-writable");
    std::fs::create_dir(&world_writable).unwrap();
    std::fs::set_permissions(&world_writable, std::fs::Permissions::from_mode(0o777)).unwrap();
    assert!(matches!(
        StatsStore::open(world_writable.join("stats.db")),
        Err(StatsError::SecurityBoundary(_))
    ));

    // Positive control: nested missing directories under a trusted parent are created privately.
    let private_nested = temp.path().join("fresh-a").join("fresh-b").join("stats.db");
    let store = StatsStore::open(&private_nested).unwrap();
    assert_eq!(
        std::fs::symlink_metadata(temp.path().join("fresh-a"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    assert_eq!(
        std::fs::symlink_metadata(temp.path().join("fresh-a").join("fresh-b"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    store.close().unwrap();
}

#[test]
fn extreme_i64_max_timestamps_refresh_rollups_and_query_without_overflow() {
    let store = StatsStore::open_in_memory().unwrap();
    let max_i64_u64 = u64::try_from(i64::MAX).unwrap();
    let top_hour_start = (max_i64_u64 / HOUR_MS) * HOUR_MS;

    let turn_start = sample_turn(
        501,
        "extreme-start",
        "/work/extreme",
        "openai",
        "gpt-4o",
        top_hour_start,
        TokenUsage {
            input_tokens: 1_000,
            output_tokens: 200,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    let turn_max = sample_turn(
        501,
        "extreme-max",
        "/work/extreme",
        "openai",
        "gpt-4o",
        max_i64_u64,
        TokenUsage {
            input_tokens: 2_000,
            output_tokens: 300,
            cached_input_tokens: 0,
            reasoning_tokens: 0,
        },
    );
    store.record_turns(&[turn_start, turn_max]).unwrap();

    let tool = ToolCallRecord {
        call_id: LogicalCallId::new(1),
        session_id: SessionId::new(501),
        turn_id: TurnId::new(1),
        record_id: StatsRecordId::new("extreme-max").unwrap(),
        project: ProjectKey::new("/work/extreme").unwrap(),
        provider: ProviderKey::new("openai").unwrap(),
        model: ModelKey::new("gpt-4o").unwrap(),
        tool_name: ToolName::new("read").unwrap(),
        timestamp_unix_ms: max_i64_u64,
        duration_ms: 25,
        args_bytes: 32,
        result_bytes: 64,
        succeeded: true,
        error_code: None,
    };
    store.record_tool_call(&tool).unwrap();

    let report = store.refresh_rollups().unwrap();
    assert_eq!(report.refreshed_hours, 1);
    assert_eq!(report.refreshed_sessions, 1);
    assert_eq!(store.pending_dirty_hours().unwrap(), 0);

    let overall = store.query_overall(&StatsFilter::default()).unwrap();
    assert_eq!(overall.turn_count, 2);
    assert_eq!(overall.input_tokens, 3_000);
    assert_eq!(overall.first_timestamp_unix_ms, Some(top_hour_start));
    assert_eq!(overall.last_timestamp_unix_ms, Some(max_i64_u64));

    let since_max = store
        .query_overall(&StatsFilter {
            time_range: TimeRange::Since {
                start_unix_ms: max_i64_u64,
            },
            ..StatsFilter::default()
        })
        .unwrap();
    assert_eq!(since_max.turn_count, 1);
    assert_eq!(since_max.input_tokens, 2_000);

    let tools = store.query_by_tool(&StatsFilter::default()).unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].call_count, 1);

    let hourly = store
        .query_time_series(&StatsFilter::default(), TimeGranularity::Hourly)
        .unwrap();
    assert_eq!(hourly.len(), 1);
    assert_eq!(hourly[0].bucket_start_unix_ms, top_hour_start);
    assert_eq!(hourly[0].usage.turn_count, 2);
}

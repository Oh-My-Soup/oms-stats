//! Integration tests for `TraceWaterfall` builder, parallel tool lanes, nested subagent tracks,
//! `O(N log N)` critical-path calculation, terminal/ASCII rendering, and fail-closed graph checks.

use oms_contracts::SessionId;
use oms_stats::{
    AsciiWaterfallOptions, ProjectKey, SpanId, StatsError, ToolName, TraceMarkerInput,
    TraceMarkerKind, TraceSpanInput, TraceSpanKind, TraceTrackInput, TraceWaterfallBuilder,
    TrackId,
};

fn make_span(
    id: &str,
    parent: Option<&str>,
    track: &str,
    kind: TraceSpanKind,
    label: &str,
    start_unix_ms: u64,
    end_unix_ms: u64,
) -> TraceSpanInput {
    TraceSpanInput {
        id: SpanId::new(id).unwrap(),
        parent_id: parent.map(|val| SpanId::new(val).unwrap()),
        track_id: TrackId::new(track).unwrap(),
        kind,
        label: label.to_owned(),
        detail: None,
        start_unix_ms,
        end_unix_ms,
        ttft_ms: None,
        tokens: None,
        cost_micro_usd: None,
        tool_name: None,
        is_error: false,
        unterminated: false,
        child_track_id: None,
    }
}

#[test]
fn computes_parallel_lanes_critical_path_and_ascii_waterfall_for_multi_track_trace() {
    let base = 1_780_000_000_000_u64;
    let mut builder = TraceWaterfallBuilder::new(SessionId::new(77))
        .with_title("Investigate build latency")
        .with_project(ProjectKey::new("/work/oms-stats").unwrap());

    builder
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "Main Agent".to_owned(),
            agent_name: Some("coordinator".to_owned()),
            model: Some("claude-sonnet-4-5".to_owned()),
        })
        .unwrap()
        .add_track(TraceTrackInput {
            id: TrackId::new("sub-scout").unwrap(),
            parent_track_id: Some(TrackId::new("main").unwrap()),
            label: "Scout Subagent".to_owned(),
            agent_name: Some("research".to_owned()),
            model: Some("gpt-4o-mini".to_owned()),
        })
        .unwrap();

    // Enclosing turn container [0..800ms]
    builder
        .add_span(make_span(
            "turn-1",
            None,
            "main",
            TraceSpanKind::Turn,
            "User turn",
            base,
            base + 800,
        ))
        .unwrap();

    // Model call 1 [0..150ms], TTFT 40ms
    let mut model_one = make_span(
        "model-1",
        Some("turn-1"),
        "main",
        TraceSpanKind::Model,
        "claude-sonnet-4-5",
        base,
        base + 150,
    );
    model_one.ttft_ms = Some(40);
    model_one.tokens = Some(12_000);
    model_one.cost_micro_usd = Some(42_000);
    builder.add_span(model_one).unwrap();

    // Two parallel tools dispatched at 150ms:
    // - fast tool `read` [150..220ms] (70ms)
    // - slow tool `bash` [150..550ms] (400ms) -> spawns subagent work inside!
    let mut fast_tool = make_span(
        "tool-fast",
        Some("turn-1"),
        "main",
        TraceSpanKind::Tool,
        "read Cargo.toml",
        base + 150,
        base + 220,
    );
    fast_tool.tool_name = Some(ToolName::new("read").unwrap());
    builder.add_span(fast_tool).unwrap();

    let mut slow_tool = make_span(
        "tool-slow",
        Some("turn-1"),
        "main",
        TraceSpanKind::Tool,
        "bash cargo test",
        base + 150,
        base + 550,
    );
    slow_tool.tool_name = Some(ToolName::new("bash").unwrap());
    slow_tool.is_error = true;
    slow_tool.detail = Some("failed auth Authorization: Bearer topsecretvalue123456789".to_owned());
    builder.add_span(slow_tool).unwrap();

    // Parallel subagent span on main [150..450ms] with child track spans [170..420ms]
    let mut sub_parent = make_span(
        "sub-call",
        Some("turn-1"),
        "main",
        TraceSpanKind::Subagent,
        "delegate scout",
        base + 150,
        base + 450,
    );
    sub_parent.child_track_id = Some(TrackId::new("sub-scout").unwrap());
    builder.add_span(sub_parent).unwrap();

    let mut sub_model = make_span(
        "sub-model",
        Some("sub-call"),
        "sub-scout",
        TraceSpanKind::Model,
        "gpt-4o-mini",
        base + 170,
        base + 300,
    );
    sub_model.tokens = Some(3_000);
    sub_model.cost_micro_usd = Some(3_000);
    builder.add_span(sub_model).unwrap();

    let mut sub_tool = make_span(
        "sub-tool",
        Some("sub-call"),
        "sub-scout",
        TraceSpanKind::Tool,
        "grep src/",
        base + 300,
        base + 420,
    );
    sub_tool.tool_name = Some(ToolName::new("grep").unwrap());
    builder.add_span(sub_tool).unwrap();

    // Final model response [600..800ms] (leaving 50ms gap [550..600] covered by turn-1)
    let mut model_two = make_span(
        "model-2",
        Some("turn-1"),
        "main",
        TraceSpanKind::Model,
        "claude-sonnet-4-5",
        base + 600,
        base + 800,
    );
    model_two.ttft_ms = Some(50);
    model_two.tokens = Some(15_000);
    model_two.cost_micro_usd = Some(55_000);
    builder.add_span(model_two).unwrap();

    builder
        .add_marker(TraceMarkerInput {
            track_id: TrackId::new("main").unwrap(),
            time_unix_ms: base + 560,
            kind: TraceMarkerKind::Compaction,
            label: "compaction 140k->38k".to_owned(),
        })
        .unwrap();

    let waterfall = builder.build().unwrap();

    // Track ordering: main first (depth 0), sub-scout second (depth 1).
    assert_eq!(waterfall.tracks.len(), 2);
    assert_eq!(waterfall.tracks[0].id.as_str(), "main");
    assert_eq!(waterfall.tracks[0].depth, 0);
    assert_eq!(waterfall.tracks[1].id.as_str(), "sub-scout");
    assert_eq!(waterfall.tracks[1].depth, 1);

    // Parallel tool + subagent calls at 150ms must occupy 3 concurrent lanes on `main`.
    assert_eq!(waterfall.tracks[0].lane_count, 3);

    // Critical path must pick `model-1 (150ms) -> tool-slow (400ms) -> model-2 (200ms) = 750ms`
    // rather than `tool-fast (70ms)` or `sub-model + sub-tool (250ms)`.
    let crit_ids: Vec<&str> = waterfall
        .critical_path
        .span_ids
        .iter()
        .map(SpanId::as_str)
        .collect();
    assert_eq!(crit_ids, vec!["model-1", "tool-slow", "model-2"]);
    assert_eq!(waterfall.critical_path.total_active_ms, 750);
    assert_eq!(waterfall.critical_path.share_of_wall_bps, 9_375);

    // Summary aggregates check.
    assert_eq!(waterfall.summary.wall_ms, 800);
    assert_eq!(waterfall.summary.turn_count, 1);
    assert_eq!(waterfall.summary.model_call_count, 3);
    assert_eq!(waterfall.summary.tool_call_count, 3);
    assert_eq!(waterfall.summary.error_count, 1);
    assert_eq!(waterfall.summary.subagent_track_count, 1);
    assert_eq!(waterfall.summary.total_tokens, 30_000);
    assert_eq!(waterfall.summary.total_cost_micro_usd, 100_000);
    assert_eq!(waterfall.summary.tool_stats[0].tool_name, "bash");
    assert_eq!(waterfall.summary.tool_stats[0].max_ms, 400);

    // Secret in tool detail was redacted during build.
    let slow_resolved = waterfall.tracks[0]
        .spans
        .iter()
        .find(|span| span.id.as_str() == "tool-slow")
        .unwrap();
    assert!(slow_resolved.on_critical_path);
    assert!(
        !slow_resolved
            .detail
            .as_deref()
            .unwrap()
            .contains("topsecretvalue")
    );
    assert!(
        slow_resolved
            .detail
            .as_deref()
            .unwrap()
            .contains("[REDACTED]")
    );

    // ASCII rendering includes critical path chain, markers, tool breakdown, and zero raw escapes.
    let ascii = waterfall.render_ascii(&AsciiWaterfallOptions::default());
    assert!(ascii.contains("Trace session:77 - Investigate build latency"));
    assert!(ascii.contains("Critical path: claude-sonnet-4-5 (150ms) -> bash cargo test (400ms) -> claude-sonnet-4-5 (200ms)"));
    assert!(ascii.contains("compaction 140k->38k"));
    assert!(ascii.contains("Tool Latency Breakdown:"));
    assert!(ascii.contains("[3 parallel lanes]"));
}

#[test]
fn sanitizes_terminal_escape_sequences_in_ascii_trace_output() {
    let base = 1_780_000_000_000_u64;
    let mut builder = TraceWaterfallBuilder::new(SessionId::new(8))
        .with_title("evil \x1b[31mRED\x1b[0m \u{202E}bidi");
    builder
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "Main \x1b]0;pwn\x07".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_span(make_span(
            "s-1",
            None,
            "main",
            TraceSpanKind::Tool,
            "tool \x1b[2Jclear",
            base,
            base + 100,
        ))
        .unwrap();

    let waterfall = builder.build().unwrap();
    let rendered = waterfall.render_ascii(&AsciiWaterfallOptions::default());
    assert!(!rendered.contains('\x1b'));
    assert!(!rendered.contains('\u{202E}'));
}

#[test]
fn rejects_cycles_dangling_references_and_invalid_timings_fail_closed() {
    let base = 1_780_000_000_000_u64;

    // 1. Span end < start fails closed.
    let mut bad_time = TraceWaterfallBuilder::new(SessionId::new(1));
    assert!(matches!(
        bad_time.add_span(make_span(
            "s-bad",
            None,
            "main",
            TraceSpanKind::Model,
            "model",
            base + 200,
            base + 100,
        )),
        Err(StatsError::InvalidTrace(_))
    ));

    // 2. Span TTFT > duration fails closed.
    let mut bad_ttft_span = make_span(
        "s-ttft",
        None,
        "main",
        TraceSpanKind::Model,
        "model",
        base,
        base + 100,
    );
    bad_ttft_span.ttft_ms = Some(101);
    assert!(matches!(
        bad_time.add_span(bad_ttft_span),
        Err(StatsError::InvalidTrace(_))
    ));

    // 3. Span cycle fails closed.
    let mut cyclic = TraceWaterfallBuilder::new(SessionId::new(2));
    cyclic
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "Main".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_span(make_span(
            "a",
            Some("b"),
            "main",
            TraceSpanKind::Tool,
            "a",
            base,
            base + 10,
        ))
        .unwrap()
        .add_span(make_span(
            "b",
            Some("a"),
            "main",
            TraceSpanKind::Tool,
            "b",
            base + 10,
            base + 20,
        ))
        .unwrap();
    assert!(matches!(cyclic.build(), Err(StatsError::InvalidTrace(_))));

    // 4. Dangling track reference fails closed.
    let mut dangling = TraceWaterfallBuilder::new(SessionId::new(3));
    dangling
        .add_span(make_span(
            "orphan",
            None,
            "nonexistent-track",
            TraceSpanKind::Tool,
            "orphan",
            base,
            base + 50,
        ))
        .unwrap();
    assert!(matches!(dangling.build(), Err(StatsError::InvalidTrace(_))));

    // 5. Track hierarchy cycle fails closed.
    let mut track_cycle = TraceWaterfallBuilder::new(SessionId::new(4));
    track_cycle
        .add_track(TraceTrackInput {
            id: TrackId::new("t-a").unwrap(),
            parent_track_id: Some(TrackId::new("t-b").unwrap()),
            label: "A".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_track(TraceTrackInput {
            id: TrackId::new("t-b").unwrap(),
            parent_track_id: Some(TrackId::new("t-a").unwrap()),
            label: "B".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap();
    assert!(matches!(
        track_cycle.build(),
        Err(StatsError::InvalidTrace(_))
    ));
}

#[test]
fn critical_path_expands_through_nested_subagent_leaves_and_handles_empty_or_instant_traces() {
    let base = 1_780_000_000_000_u64;
    let mut builder = TraceWaterfallBuilder::new(SessionId::new(55));
    builder
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "Main".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_track(TraceTrackInput {
            id: TrackId::new("sub").unwrap(),
            parent_track_id: Some(TrackId::new("main").unwrap()),
            label: "Worker".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_span(make_span(
            "m1",
            None,
            "main",
            TraceSpanKind::Model,
            "plan",
            base,
            base + 100,
        ))
        .unwrap()
        .add_span(make_span(
            "fast-tool",
            None,
            "main",
            TraceSpanKind::Tool,
            "stat",
            base + 100,
            base + 180,
        ))
        .unwrap()
        .add_span(make_span(
            "sub-wrap",
            None,
            "main",
            TraceSpanKind::Subagent,
            "worker",
            base + 100,
            base + 700,
        ))
        .unwrap()
        .add_span(make_span(
            "sub-m",
            Some("sub-wrap"),
            "sub",
            TraceSpanKind::Model,
            "sub-model",
            base + 120,
            base + 320,
        ))
        .unwrap()
        .add_span(make_span(
            "sub-t",
            Some("sub-wrap"),
            "sub",
            TraceSpanKind::Tool,
            "sub-tool",
            base + 320,
            base + 670,
        ))
        .unwrap()
        .add_span(make_span(
            "m2",
            None,
            "main",
            TraceSpanKind::Model,
            "synthesize",
            base + 800,
            base + 900,
        ))
        .unwrap();

    let waterfall = builder.build().unwrap();
    let crit_ids: Vec<&str> = waterfall
        .critical_path
        .span_ids
        .iter()
        .map(SpanId::as_str)
        .collect();
    assert_eq!(crit_ids, vec!["m1", "sub-m", "sub-t", "m2"]);
    // 100 + 200 + 350 + 100 = 750ms; wall = 900ms; gap [700..800] = 100ms idle!
    assert_eq!(waterfall.critical_path.total_active_ms, 750);
    assert_eq!(waterfall.summary.wall_ms, 900);
    assert_eq!(waterfall.summary.idle_ms, 100);

    // Empty and zero-duration traces render cleanly without division by zero.
    let empty_wf = TraceWaterfallBuilder::new(SessionId::new(56))
        .build()
        .unwrap();
    assert_eq!(empty_wf.summary.wall_ms, 0);
    assert!(
        empty_wf
            .render_ascii(&AsciiWaterfallOptions::default())
            .contains("wall 0ms")
    );

    let mut zero_builder = TraceWaterfallBuilder::new(SessionId::new(57));
    zero_builder
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "Main".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_span(make_span(
            "instant",
            None,
            "main",
            TraceSpanKind::Tool,
            "noop",
            base,
            base,
        ))
        .unwrap();
    let zero_wf = zero_builder.build().unwrap();
    assert_eq!(zero_wf.summary.wall_ms, 0);
    assert!(
        zero_wf
            .render_ascii(&AsciiWaterfallOptions::default())
            .contains("noop")
    );
}

//! Integration tests for single-file HTML/CSS/SVG dashboard generation, aggressive `XSS`
//! escaping, zero external CDN requests, credential redaction, private file writes, and the
//! loopback-only (`127.0.0.1`) ephemeral HTTP preview server with DNS-rebinding protection.

use oms_contracts::{LogicalCallId, ProviderFinishReason, SessionId, TokenUsage, TurnId};
use oms_stats::{
    AgentRole, AiuReport, DASHBOARD_CSP, DashboardPreviewServer, DashboardRenderInput,
    MAX_HTTP_HEADER_BYTES, ModelKey, PreviewServerConfig, ProjectKey, ProviderKey, SpanId,
    StatsFilter, StatsRecordId, StatsStore, TimeGranularity, ToolCallRecord, ToolName,
    TraceMarkerInput, TraceMarkerKind, TraceSpanInput, TraceSpanKind, TraceTrackInput,
    TraceWaterfallBuilder, TrackId, TurnUsageRecord, escape_html, render_dashboard_html,
    write_dashboard_html_file,
};
use tempfile::TempDir;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

const SAMPLE_TS_MS: u64 = 1_781_481_600_000;

async fn send_raw_http(addr: std::net::SocketAddr, raw_request: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(raw_request).await.unwrap();
    stream.shutdown().await.unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    String::from_utf8(response).unwrap()
}

#[test]
fn dashboard_html_is_self_contained_escapes_xss_payloads_and_redacts_secrets() {
    let store = StatsStore::open_in_memory().unwrap();
    let xss_project = "/work/<script>alert('proj')</script>\"onmouseover='x'";
    let xss_model = "model-\"><img src=x onerror=alert(1)>";
    let xss_tool = "tool</title><svg onload=alert(2)>";

    let turn = TurnUsageRecord {
        record_id: StatsRecordId::new("xss-rec").unwrap(),
        session_id: SessionId::new(1),
        turn_id: TurnId::new(1),
        project: ProjectKey::new(xss_project).unwrap(),
        provider: ProviderKey::new("openai").unwrap(),
        model: ModelKey::new(xss_model).unwrap(),
        agent_role: AgentRole::Main,
        timestamp_unix_ms: SAMPLE_TS_MS,
        duration_ms: Some(420),
        ttft_ms: Some(90),
        usage: TokenUsage {
            input_tokens: 12_000,
            output_tokens: 1_500,
            cached_input_tokens: 3_000,
            reasoning_tokens: 200,
        },
        cache_write_tokens: 500,
        cost: None,
        uncached_input_cost_micro_usd: None,
        cost_unpriced: false,
        aiu: AiuReport::Reported {
            nano_aiu: 500_000_000,
        },
        finish_reason: ProviderFinishReason::Stop,
        error_summary: None,
    };
    store.record_turn(&turn).unwrap();

    let tool_call = ToolCallRecord {
        call_id: LogicalCallId::new(1),
        session_id: SessionId::new(1),
        turn_id: TurnId::new(1),
        record_id: StatsRecordId::new("xss-rec").unwrap(),
        project: ProjectKey::new(xss_project).unwrap(),
        provider: ProviderKey::new("openai").unwrap(),
        model: ModelKey::new(xss_model).unwrap(),
        tool_name: ToolName::new(xss_tool).unwrap(),
        timestamp_unix_ms: SAMPLE_TS_MS + 50,
        duration_ms: 85,
        args_bytes: 64,
        result_bytes: 512,
        succeeded: true,
        error_code: None,
    };
    store.record_tool_call(&tool_call).unwrap();

    let snapshot = store
        .build_dashboard_snapshot(&StatsFilter::default(), TimeGranularity::Daily, 10)
        .unwrap();

    let mut trace_builder = TraceWaterfallBuilder::new(SessionId::new(1))
        .with_title("Trace </style><script>alert('trace')</script> sk-proj-supersecret1234567890");
    trace_builder
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "<b>Main</b>".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap()
        .add_span(TraceSpanInput {
            id: SpanId::new("sp-1").unwrap(),
            parent_id: None,
            track_id: TrackId::new("main").unwrap(),
            kind: TraceSpanKind::Model,
            label: "<img src=x onerror=alert('span')>".to_owned(),
            detail: Some("https://admin:hunter2@internal.example/api `backtick`".to_owned()),
            start_unix_ms: SAMPLE_TS_MS,
            end_unix_ms: SAMPLE_TS_MS + 420,
            ttft_ms: Some(90),
            tokens: Some(13_500),
            cost_micro_usd: Some(25_000),
            tool_name: None,
            is_error: false,
            unterminated: false,
            child_track_id: None,
        })
        .unwrap()
        .add_marker(TraceMarkerInput {
            track_id: TrackId::new("main").unwrap(),
            time_unix_ms: SAMPLE_TS_MS + 200,
            kind: TraceMarkerKind::ModelChange,
            label: "<script>alert('marker')</script>".to_owned(),
        })
        .unwrap();
    let trace = trace_builder.build().unwrap();

    let html = render_dashboard_html(&DashboardRenderInput {
        title: "OMS Dashboard <script>alert('title')</script>".to_owned(),
        snapshot,
        traces: vec![trace],
        generated_at_unix_ms: SAMPLE_TS_MS + 1_000,
    })
    .unwrap();

    // Must be complete standalone HTML5 with strict CSP, embedded CSS, and inline SVGs.
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains(DASHBOARD_CSP));
    assert!(html.contains("<style>"));
    assert!(html.contains("<svg class=\"chart-svg\""));
    assert!(html.contains("<svg class=\"waterfall-svg\""));
    assert!(html.contains("class=\"span-bar kind-model critical\""));

    // Zero external CDN references, zero <script>/<link>/<img> tags, and zero event-handler
    // attributes inside any actual HTML/SVG tag.
    let lower = html.to_ascii_lowercase();
    assert!(!lower.contains("<script"));
    assert!(!lower.contains("<link"));
    assert!(!lower.contains("<img"));
    assert!(!lower.contains("src=\"http"));
    assert!(!lower.contains("href=\"http"));
    assert!(!lower.contains("url(http"));

    // Structural tag audit: walk every real `<...>` tag in the document and verify every tag name
    // is in the safe static allowlist and carries zero `on*=` event handler attributes or external
    // URLs.
    let allowed_tags = [
        "!doctype", "html", "head", "meta", "title", "style", "body", "main", "header", "div",
        "h1", "h2", "h3", "p", "section", "svg", "line", "text", "rect", "circle", "table",
        "thead", "tbody", "tr", "th", "td", "article", "span", "details", "summary", "pre",
    ];
    let mut rest = html.as_str();
    while let Some((_before, after_open)) = rest.split_once('<') {
        let (tag_body, after_close) = after_open
            .split_once('>')
            .expect("every HTML tag must close cleanly");
        let tag_lower = tag_body.to_ascii_lowercase();
        let tag_name = tag_lower
            .trim_start_matches('/')
            .split(|ch: char| ch.is_whitespace() || ch == '/')
            .next()
            .unwrap_or("");
        assert!(
            allowed_tags.contains(&tag_name),
            "unexpected HTML/SVG tag `<{tag_body}>`"
        );
        assert!(
            !tag_lower.contains("onerror")
                && !tag_lower.contains("onload")
                && !tag_lower.contains("onmouseover")
                && !tag_lower.contains("http://")
                && !tag_lower.contains("https://"),
            "unsafe attribute or external URL inside tag `<{tag_body}>`"
        );
        rest = after_close;
    }

    // Escaped payloads must be safely represented as HTML entities.
    assert!(html.contains("&lt;script&gt;alert(&#x27;title&#x27;)&lt;/script&gt;"));
    assert!(html.contains("&lt;img src=x onerror=alert(&#x27;span&#x27;)&gt;"));
    assert!(html.contains("&quot;onmouseover=&#x27;x&#x27;"));
    assert!(html.contains("&#x60;backtick&#x60;"));

    // Credentials must be redacted and never leak into the HTML document.
    assert!(!html.contains("sk-proj-supersecret1234567890"));
    assert!(!html.contains("hunter2"));
    assert!(html.contains("https://[REDACTED]@internal.example/api"));

    // Direct escape_html verification for all 6 metacharacters + NUL removal.
    assert_eq!(
        escape_html("&<>\"'`\0ok"),
        "&amp;&lt;&gt;&quot;&#x27;&#x60;ok"
    );

    // Atomic private file write succeeds and enforces 0600 on Unix.
    let temp = TempDir::new().unwrap();
    let out_file = temp.path().join("exports").join("dashboard.html");
    write_dashboard_html_file(&out_file, &html).unwrap();
    let written = std::fs::read_to_string(&out_file).unwrap();
    assert_eq!(written, html);

    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let mode = std::fs::metadata(&out_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let link_target = temp.path().join("exports").join("link.html");
        symlink(&out_file, &link_target).unwrap();
        assert!(write_dashboard_html_file(&link_target, &html).is_err());
    }
}

#[tokio::test]
async fn preview_server_binds_loopback_enforces_host_anti_rebinding_and_shuts_down_cleanly() {
    let html = "<!DOCTYPE html><html><body><h1>OMS Preview</h1></body></html>".to_owned();
    let config = PreviewServerConfig {
        snapshot_json: Some(r#"{"turns":42}"#.to_owned()),
        ..PreviewServerConfig::default()
    };
    let server = DashboardPreviewServer::start_with_config(html.clone(), config)
        .await
        .unwrap();

    let addr = server.local_addr();
    assert!(addr.ip().is_loopback());
    assert_eq!(addr.ip().to_string(), "127.0.0.1");
    assert!(addr.port() > 0);
    assert_eq!(server.url(), format!("http://127.0.0.1:{}/", addr.port()));

    // 1. Valid GET / with matching loopback Host returns 200 + strict security headers, zero CORS.
    let ok_req = format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", addr.port());
    let ok_resp = send_raw_http(addr, ok_req.as_bytes()).await;
    assert!(ok_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(ok_resp.contains("Content-Type: text/html; charset=utf-8\r\n"));
    assert!(ok_resp.contains(&format!("Content-Security-Policy: {DASHBOARD_CSP}\r\n")));
    assert!(ok_resp.contains("X-Content-Type-Options: nosniff\r\n"));
    assert!(ok_resp.contains("X-Frame-Options: DENY\r\n"));
    assert!(!ok_resp.contains("Access-Control-Allow-Origin"));
    assert!(ok_resp.ends_with(&html));

    // 2. Valid GET /api/snapshot with localhost Host returns configured JSON.
    let snap_req = format!(
        "GET /api/snapshot HTTP/1.1\r\nHost: localhost:{}\r\n\r\n",
        addr.port()
    );
    let snap_resp = send_raw_http(addr, snap_req.as_bytes()).await;
    assert!(snap_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(snap_resp.contains("Content-Type: application/json; charset=utf-8\r\n"));
    assert!(snap_resp.ends_with(r#"{"turns":42}"#));

    // 3. Valid GET /health returns 200 JSON.
    let health_req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
        addr.port()
    );
    let health_resp = send_raw_http(addr, health_req.as_bytes()).await;
    assert!(health_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(health_resp.ends_with(r#"{"status":"ok"}"#));

    // 4. DNS-rebinding Host headers (public domain, missing Host, userinfo spoof) rejected with 403.
    let rebind_req = b"GET / HTTP/1.1\r\nHost: attacker.evil.example\r\n\r\n";
    let rebind_resp = send_raw_http(addr, rebind_req).await;
    assert!(rebind_resp.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    let missing_host_resp = send_raw_http(addr, b"GET / HTTP/1.1\r\n\r\n").await;
    assert!(missing_host_resp.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    let spoof_host_resp = send_raw_http(
        addr,
        b"GET / HTTP/1.1\r\nHost: 127.0.0.1@evil.example\r\n\r\n",
    )
    .await;
    assert!(spoof_host_resp.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    // 4b. HEAD / returns 200 OK with Content-Length and empty body.
    let head_req = format!("HEAD / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", addr.port());
    let head_resp = send_raw_http(addr, head_req.as_bytes()).await;
    assert!(head_resp.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(head_resp.contains(&format!("Content-Length: {}\r\n", html.len())));
    assert!(head_resp.ends_with("\r\n\r\n"));

    // 5. Wrong-port loopback Host header is rejected with 403 Forbidden.
    let wrong_port = if addr.port() == 65_535 {
        1
    } else {
        addr.port() + 1
    };
    let wrong_port_req = format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{wrong_port}\r\n\r\n");
    let wrong_port_resp = send_raw_http(addr, wrong_port_req.as_bytes()).await;
    assert!(wrong_port_resp.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    // 6. Non-GET/HEAD method rejected with 405 Method Not Allowed.
    let post_req = format!("POST / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n", addr.port());
    let post_resp = send_raw_http(addr, post_req.as_bytes()).await;
    assert!(post_resp.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));

    // 7. Unknown route returns 404 Not Found.
    let missing_req = format!(
        "GET /does-not-exist HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
        addr.port()
    );
    let missing_resp = send_raw_http(addr, missing_req.as_bytes()).await;
    assert!(missing_resp.starts_with("HTTP/1.1 404 Not Found\r\n"));

    // 8. Oversized request header block returns 431.
    let huge_header = format!(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Pad: {}\r\n\r\n",
        addr.port(),
        "A".repeat(MAX_HTTP_HEADER_BYTES + 256)
    );
    let huge_resp = send_raw_http(addr, huge_header.as_bytes()).await;
    assert!(huge_resp.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"));

    // 9. Graceful shutdown closes listener cleanly.
    server.shutdown().await;
    assert!(TcpStream::connect(addr).await.is_err());
}

#[test]
fn svg_labels_redact_before_truncating_url_userinfo_and_prefixed_tokens() {
    use oms_stats::{
        AsciiWaterfallOptions, CriticalPath, REDACTED_MARKER, TraceSpan, TraceSummary, TraceTrack,
        TraceWaterfall,
    };

    let store = StatsStore::open_in_memory().unwrap();
    let url_model = "https://user:SuperSecret123@host.example/v1";
    let token_model = "my-custom-model-sk-proj-VeryLongSecretToken1234567890";

    for (rec_id, model_raw) in [("url-model", url_model), ("tok-model", token_model)] {
        let turn = TurnUsageRecord {
            record_id: StatsRecordId::new(rec_id).unwrap(),
            session_id: SessionId::new(10),
            turn_id: TurnId::new(1),
            project: ProjectKey::new("/work/redaction").unwrap(),
            provider: ProviderKey::new("openai").unwrap(),
            model: ModelKey::new(model_raw).unwrap(),
            agent_role: AgentRole::Main,
            timestamp_unix_ms: SAMPLE_TS_MS,
            duration_ms: Some(120),
            ttft_ms: Some(30),
            usage: TokenUsage {
                input_tokens: 1_000,
                output_tokens: 200,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
            },
            cache_write_tokens: 0,
            cost: None,
            uncached_input_cost_micro_usd: None,
            cost_unpriced: false,
            aiu: AiuReport::NotApplicable,
            finish_reason: ProviderFinishReason::Stop,
            error_summary: None,
        };
        store.record_turn(&turn).unwrap();
    }

    let snapshot = store
        .build_dashboard_snapshot(&StatsFilter::default(), TimeGranularity::Daily, 10)
        .unwrap();

    // Construct a TraceWaterfall directly (bypassing TraceWaterfallBuilder redaction) with
    // credentialed URLs and prefixed tokens crossing column 27 in both track and span labels.
    let direct_trace = TraceWaterfall {
        session_id: SessionId::new(10),
        title: Some("direct-trace".to_owned()),
        project: Some(ProjectKey::new("/work/redaction").unwrap()),
        started_at_unix_ms: SAMPLE_TS_MS,
        ended_at_unix_ms: SAMPLE_TS_MS + 500,
        tracks: vec![TraceTrack {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            depth: 0,
            label: "track https://admin:TrackSecret999@internal.example/v1".to_owned(),
            agent_name: None,
            model: None,
            lane_count: 1,
            spans: vec![
                TraceSpan {
                    id: SpanId::new("sp-url").unwrap(),
                    parent_id: None,
                    track_id: TrackId::new("main").unwrap(),
                    kind: TraceSpanKind::Model,
                    label: "call https://user:SpanUrlSecret777@api.example/v1".to_owned(),
                    detail: None,
                    start_unix_ms: SAMPLE_TS_MS,
                    end_unix_ms: SAMPLE_TS_MS + 250,
                    duration_ms: 250,
                    ttft_ms: Some(40),
                    tokens: Some(1_000),
                    cost_micro_usd: Some(5_000),
                    tool_name: None,
                    is_error: false,
                    unterminated: false,
                    child_track_id: None,
                    depth: 0,
                    lane: 0,
                    on_critical_path: true,
                },
                TraceSpan {
                    id: SpanId::new("sp-tok").unwrap(),
                    parent_id: None,
                    track_id: TrackId::new("main").unwrap(),
                    kind: TraceSpanKind::Tool,
                    label: "exec prefix-sk-ant-api03-SpanTokenSecret888999000".to_owned(),
                    detail: None,
                    start_unix_ms: SAMPLE_TS_MS + 250,
                    end_unix_ms: SAMPLE_TS_MS + 500,
                    duration_ms: 250,
                    ttft_ms: None,
                    tokens: None,
                    cost_micro_usd: None,
                    tool_name: Some(ToolName::new("bash").unwrap()),
                    is_error: false,
                    unterminated: false,
                    child_track_id: None,
                    depth: 0,
                    lane: 0,
                    on_critical_path: true,
                },
            ],
            markers: Vec::new(),
        }],
        critical_path: CriticalPath {
            span_ids: vec![
                SpanId::new("sp-url").unwrap(),
                SpanId::new("sp-tok").unwrap(),
            ],
            total_active_ms: 500,
            share_of_wall_bps: 10_000,
        },
        summary: TraceSummary {
            wall_ms: 500,
            active_ms: 500,
            idle_ms: 0,
            model_ms: 250,
            tool_ms: 250,
            subagent_ms: 0,
            turn_count: 1,
            model_call_count: 1,
            tool_call_count: 1,
            error_count: 0,
            subagent_track_count: 0,
            total_tokens: 1_000,
            total_cost_micro_usd: 5_000,
            tool_stats: Vec::new(),
        },
    };

    let ascii = direct_trace.render_ascii(&AsciiWaterfallOptions::default());
    for secret in [
        "TrackSecret",
        "SpanUrlSecret",
        "SpanTokenSecret",
        "admin:Track",
        "user:SpanUrl",
        "sk-ant-api03",
    ] {
        assert!(
            !ascii.contains(secret),
            "ASCII trace leaked secret fragment `{secret}`:\n{ascii}"
        );
    }

    let html = render_dashboard_html(&DashboardRenderInput {
        title: "Redaction Order Regression".to_owned(),
        snapshot,
        traces: vec![direct_trace],
        generated_at_unix_ms: SAMPLE_TS_MS + 1_000,
    })
    .unwrap();

    for secret in [
        "SuperSecret",
        "user:Super",
        "VeryLongSecret",
        "sk-proj-Very",
        "TrackSecret",
        "admin:Track",
        "SpanUrlSecret",
        "user:SpanUrl",
        "SpanTokenSecret",
        "sk-ant-api03",
    ] {
        assert!(
            !html.contains(secret),
            "rendered HTML/SVG leaked secret fragment `{secret}`"
        );
    }
    assert!(html.contains(REDACTED_MARKER));
}

#[tokio::test]
async fn preview_server_rejects_duplicate_host_malformed_header_names_and_portless_ephemeral_host()
{
    let html = "<!DOCTYPE html><html><body><h1>Hardened</h1></body></html>".to_owned();
    let server = DashboardPreviewServer::start(html).await.unwrap();
    let addr = server.local_addr();
    assert_ne!(addr.port(), 80);

    // Duplicate Host headers (evil first, valid second AND duplicate valid) fail closed with 400.
    let dup_evil_first = format!(
        "GET / HTTP/1.1\r\nHost: evil.example\r\nHost: 127.0.0.1:{}\r\n\r\n",
        addr.port()
    );
    let dup_evil_resp = send_raw_http(addr, dup_evil_first.as_bytes()).await;
    assert!(
        dup_evil_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"),
        "expected 400 for duplicate Host, got: {dup_evil_resp}"
    );

    let dup_same = format!(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nHost: 127.0.0.1:{}\r\n\r\n",
        addr.port(),
        addr.port()
    );
    let dup_same_resp = send_raw_http(addr, dup_same.as_bytes()).await;
    assert!(dup_same_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    // Whitespace before `:` or leading whitespace in header names fails closed with 400 per RFC 9112 §5.1.
    let space_before_colon = format!("GET / HTTP/1.1\r\nHost : 127.0.0.1:{}\r\n\r\n", addr.port());
    let space_before_resp = send_raw_http(addr, space_before_colon.as_bytes()).await;
    assert!(space_before_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    let leading_space_name = format!("GET / HTTP/1.1\r\n Host: 127.0.0.1:{}\r\n\r\n", addr.port());
    let leading_space_resp = send_raw_http(addr, leading_space_name.as_bytes()).await;
    assert!(leading_space_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    let bad_other_header = format!(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Pad : value\r\n\r\n",
        addr.port()
    );
    let bad_other_resp = send_raw_http(addr, bad_other_header.as_bytes()).await;
    assert!(bad_other_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    // Malformed header without colon and bare-LF smuggling fail closed with 400.
    let no_colon = format!(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nInvalidHeaderLine\r\n\r\n",
        addr.port()
    );
    let no_colon_resp = send_raw_http(addr, no_colon.as_bytes()).await;
    assert!(no_colon_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    let bare_lf = format!(
        "GET / HTTP/1.1\r\nX-Ok: a\nHost: evil.example\r\nHost: 127.0.0.1:{}\r\n\r\n",
        addr.port()
    );
    let bare_lf_resp = send_raw_http(addr, bare_lf.as_bytes()).await;
    assert!(bare_lf_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    // Portless loopback Host headers are rejected on non-80 ephemeral ports.
    let portless_ip = send_raw_http(addr, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").await;
    assert!(portless_ip.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    let portless_localhost =
        send_raw_http(addr, b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(portless_localhost.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    // Non-canonical ports (+port / leading zero) are rejected.
    let plus_port = format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:+{}\r\n\r\n", addr.port());
    let plus_port_resp = send_raw_http(addr, plus_port.as_bytes()).await;
    assert!(plus_port_resp.starts_with("HTTP/1.1 403 Forbidden\r\n"));

    server.shutdown().await;
}

#[test]
fn dashboard_renderer_aborts_incrementally_when_large_traces_exceed_html_byte_cap() {
    use oms_stats::{MAX_DASHBOARD_HTML_BYTES, MAX_DASHBOARD_TRACES, MAX_TRACE_SPANS, StatsError};

    let store = StatsStore::open_in_memory().unwrap();
    let snapshot = store
        .build_dashboard_snapshot(&StatsFilter::default(), TimeGranularity::Daily, 5)
        .unwrap();

    let mut builder = TraceWaterfallBuilder::new(SessionId::new(99)).with_title("dense-trace");
    builder
        .add_track(TraceTrackInput {
            id: TrackId::new("main").unwrap(),
            parent_track_id: None,
            label: "Main Agent".to_owned(),
            agent_name: None,
            model: None,
        })
        .unwrap();
    for idx in 0..MAX_TRACE_SPANS {
        let offset = u64::try_from(idx).unwrap() * 5;
        builder
            .add_span(TraceSpanInput {
                id: SpanId::new(format!("sp-{idx}")).unwrap(),
                parent_id: None,
                track_id: TrackId::new("main").unwrap(),
                kind: TraceSpanKind::Tool,
                label: format!("tool execution step {idx}"),
                detail: Some(format!("span detail payload {idx}")),
                start_unix_ms: SAMPLE_TS_MS + offset,
                end_unix_ms: SAMPLE_TS_MS + offset + 4,
                ttft_ms: None,
                tokens: None,
                cost_micro_usd: None,
                tool_name: None,
                is_error: false,
                unterminated: false,
                child_track_id: None,
            })
            .unwrap();
    }
    let trace = builder.build().unwrap();
    let traces = vec![trace; MAX_DASHBOARD_TRACES];

    let err = render_dashboard_html(&DashboardRenderInput {
        title: "Large Multi-Trace Dashboard".to_owned(),
        snapshot,
        traces,
        generated_at_unix_ms: SAMPLE_TS_MS,
    })
    .unwrap_err();

    match err {
        StatsError::LimitExceeded {
            resource,
            observed,
            max,
        } => {
            let cap_u64 = u64::try_from(MAX_DASHBOARD_HTML_BYTES).unwrap();
            assert_eq!(resource, "dashboard_html_bytes");
            assert_eq!(max, cap_u64);
            assert!(observed > cap_u64);
            // Incremental span/trace cap enforcement aborts immediately upon crossing 8 MiB
            // instead of materializing all 32 traces (~160+ MiB).
            assert!(
                observed < cap_u64 + 64 * 1024,
                "expected incremental abort near {cap_u64}, observed {observed}"
            );
        }
        other => panic!("expected LimitExceeded, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn write_dashboard_html_file_refuses_symlinked_ancestors_and_world_writable_parents() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    use oms_stats::StatsError;

    let html = "<!DOCTYPE html><html><body>ok</body></html>";
    let temp = TempDir::new().unwrap();
    let outside = temp.path().join("outside");
    std::fs::create_dir(&outside).unwrap();
    let existing_sub = outside.join("existing-sub");
    std::fs::create_dir(&existing_sub).unwrap();

    let linked_ancestor = temp.path().join("linked-ancestor");
    symlink(&outside, &linked_ancestor).unwrap();

    // Missing child directory under a symlinked ancestor must fail closed without creating dirs.
    assert!(matches!(
        write_dashboard_html_file(&linked_ancestor.join("new-sub").join("dash.html"), html),
        Err(StatsError::SecurityBoundary(_))
    ));
    assert!(!outside.join("new-sub").exists());

    // Existing child directory under a symlinked ancestor must also fail closed.
    assert!(matches!(
        write_dashboard_html_file(
            &linked_ancestor.join("existing-sub").join("dash.html"),
            html
        ),
        Err(StatsError::SecurityBoundary(_))
    ));
    assert!(!existing_sub.join("dash.html").exists());

    // World-writable non-shared parent directory fails closed.
    let world_writable = temp.path().join("world-writable");
    std::fs::create_dir(&world_writable).unwrap();
    std::fs::set_permissions(&world_writable, std::fs::Permissions::from_mode(0o777)).unwrap();
    assert!(matches!(
        write_dashboard_html_file(&world_writable.join("dash.html"), html),
        Err(StatsError::SecurityBoundary(_))
    ));
    assert!(!world_writable.join("dash.html").exists());

    // Positive control: nested missing directories under a trusted parent succeed privately.
    let ok_path = temp
        .path()
        .join("export-a")
        .join("export-b")
        .join("dash.html");
    write_dashboard_html_file(&ok_path, html).unwrap();
    assert_eq!(std::fs::read_to_string(&ok_path).unwrap(), html);
    assert_eq!(
        std::fs::symlink_metadata(&ok_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
}

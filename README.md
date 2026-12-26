# oms-stats

Opt-in cross-session **SQLite WAL** usage rollup engine, exact checked **USD/AIU** tracker, bounded offline BPE-class tokenizer (**`oms toks`**), **`/trace`** span-waterfall builder & terminal renderer, and self-contained single-file **HTML/CSS/SVG** local dashboard (+ optional loopback-only preview server) for [OMS](https://github.com/Oh-My-Soup/oms-next).

## Capabilities

- **Cross-Session SQLite WAL Rollup Engine (`StatsStore`)**:
  - Durable `SQLite` WAL (`PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL; PRAGMA foreign_keys = ON;`) with idempotent `(session_id, record_id)` turn upserts and `(session_id, call_id)` tool-call upserts.
  - Trigger-backed materialized hourly turn/tool rollups and per-session rollups with millisecond-exact hybrid range queries across interior aligned hours and sub-hour boundary edges.
  - Tracks input, output, cached-read, cache-write, and reasoning tokens; exact `u128` `micro-USD` cost breakdowns integrated with `oms-model-catalog`; cache hit rate and prompt cache cost savings; server-reported `nano-AIU` credits (including lower-bound `+` tracking for missing billing frames) and cross-provider normalized AIU units; tool call counts, error rates, and avg/max latencies; model, provider, project, tool, and session breakdowns; and `UTC` hourly, daily, Monday-aligned weekly, and calendar-monthly time series.
- **Offline Tokenizer & Cost Estimator (`OfflineTokenizer` / `oms toks`)**:
  - Pure-Rust Unicode pretokenization scanners and calibrated piece estimators across `o200k_base`, `cl100k_base`, `claude-v3`, `claude-v4`, `qwen3`, `deepseek-v3`, `llama4`, and `gemini`.
  - Streams `UTF-8` strings, readers/`stdin`, workspace-confined files (`oms-platform-fs-safe::ConfinedRoot`), and local files in fixed `64 KiB` chunks with a configurable hard byte cap (`DEFAULT_MAX_INPUT_BYTES = 16 MiB`) so peak memory stays strictly bounded (`CS-37`).
  - Estimates exact `micro-USD` prompt/completion costs and context-window utilization against `oms-model-catalog` rate cards.
- **Trace Waterfall Viewer (`/trace`)**:
  - `TraceWaterfallBuilder` validates span trees, hierarchical tracks (main + nested subagents), parallel execution lanes, and point markers fail-closed (rejecting duplicates, dangling links, cycles, depth overflow, and invalid timings).
  - Computes the exact `O(N log N)` longest non-overlapping **Critical Path** over leaf execution spans, active vs. idle wall time via interval union, and per-tool latency summaries.
  - Renders compact, terminal-safe ASCII waterfalls (`render_waterfall_ascii`) with ANSI/bidi sanitization via `oms-sdk::sanitize_terminal_text`.
- **Self-Contained HTML/CSS/SVG Dashboard & Optional Loopback Preview Server**:
  - `render_dashboard_html` generates a single standalone HTML5 document with embedded CSS and inline SVG charts (time series, model cost share, and trace waterfalls with critical-path highlights) requiring **zero external CDN requests** and **zero JavaScript**.
  - `DashboardPreviewServer` optionally serves the rendered dashboard exclusively on `127.0.0.1` (ephemeral port by default) with DNS-rebinding `Host` validation, bounded header reads, connection limits, and strict security response headers.

## RFC-0001 / RFC-0002 Security Model

- **`#![forbid(unsafe_code)]`**: Zero `unsafe` anywhere in the crate (`CS-15`, `CS-64`).
- **Private Local Storage**: Refuses symlinked database paths, HTML export paths, and parent directories; creates private parent directories (`0o700` on Unix / owner-only ACLs on Windows) and private database/sidecar files (`0o600` on Unix) before `SQLite` opens them.
- **Checked Integer Math (`CS-36`)**: Exact `u128` `micro-USD`, `nano-AIU`, basis-point ratios, and checked `SQLite` integer boundary conversions fail closed on overflow.
- **Explicit Bounds (`CS-37`)**: Hard caps on ingest batches, tokenizer input bytes, trace spans/tracks/markers/depth, dashboard HTML bytes, preview HTTP headers, and concurrent connections.
- **Secret Redaction & XSS Defense (`CS-54`, `CS-56`, `R19`)**: Boundary-aware credential redaction scrubs API keys, auth headers, and URL userinfo from errors, stored failure diagnostics, trace spans, and HTML exports. Every dynamic string in HTML/SVG passes through strict HTML escaping under `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'`.
- **Loopback-Only Preview & Anti-Rebinding**: `DashboardPreviewServer` binds exclusively to `127.0.0.1`, emits zero CORS headers, rejects duplicate `Host` headers and malformed header names (`400 Bad Request`), and rejects any non-loopback or missing/mismatched-port `Host` header (`403 Forbidden`).

## Development

Requires Rust 1.100.1 with sibling OMS repositories checked out alongside `oms-stats`.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)

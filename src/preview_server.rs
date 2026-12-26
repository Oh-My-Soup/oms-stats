//! Hardened loopback-only (`127.0.0.1`) ephemeral HTTP preview server for the single-file
//! dashboard renderer.
//!
//! # Security Model (RFC-0001 / RFC-0002)
//! - Strictly binds only to `127.0.0.1` (IPv4 loopback) on an ephemeral port by default; wildcard
//!   or remote interfaces are impossible by construction.
//! - Rejects DNS-rebinding attempts by validating that the HTTP `Host` header appears exactly
//!   once, uses valid RFC 9112 §5.1 header-name syntax (no whitespace before `:`), and matches
//!   `127.0.0.1:<bound_port>` or `localhost:<bound_port>` (allowing portless loopback `Host` only
//!   when bound to default HTTP port `80`), returning `400 Bad Request` on duplicate/malformed
//!   headers and `403 Forbidden` on disallowed hosts.
//! - Emits strict security headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`,
//!   `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`) and zero
//!   CORS headers.
//! - Enforces bounded request header reads (`MAX_HTTP_HEADER_BYTES`), per-connection timeouts,
//!   and a concurrency semaphore (`CS-37`).

use std::{
    io::{self, ErrorKind},
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Semaphore, watch},
    task::JoinHandle,
    time::timeout,
};

use crate::{
    dashboard::{DASHBOARD_CSP, MAX_DASHBOARD_HTML_BYTES},
    error::StatsError,
};

/// Maximum HTTP request header block size accepted by [`DashboardPreviewServer`] (`8 KiB`, `CS-37`).
pub const MAX_HTTP_HEADER_BYTES: usize = 8 * 1024;

/// Default maximum simultaneous preview connections (`CS-37`).
pub const DEFAULT_MAX_PREVIEW_CONNECTIONS: usize = 32;

/// Default per-connection read/write timeout in milliseconds.
pub const DEFAULT_PREVIEW_TIMEOUT_MS: u64 = 5_000;

/// Configuration for [`DashboardPreviewServer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewServerConfig {
    /// Loopback TCP port (`0` selects an OS-assigned ephemeral port on `127.0.0.1`).
    pub port: u16,
    /// Maximum concurrent TCP connections (`1..=256`).
    pub max_connections: usize,
    /// Per-connection read/write timeout in milliseconds (`100..=60_000`).
    pub connection_timeout_ms: u64,
    /// Optional pre-serialized JSON snapshot served at `GET /api/snapshot`.
    pub snapshot_json: Option<String>,
}

impl Default for PreviewServerConfig {
    fn default() -> Self {
        Self {
            port: 0,
            max_connections: DEFAULT_MAX_PREVIEW_CONNECTIONS,
            connection_timeout_ms: DEFAULT_PREVIEW_TIMEOUT_MS,
            snapshot_json: None,
        }
    }
}

/// Handle to a running loopback-only (`127.0.0.1`) HTTP preview server.
///
/// Dropping this handle cancels the background listener immediately; call
/// [`DashboardPreviewServer::shutdown`] to await clean termination deterministically.
#[derive(Debug)]
pub struct DashboardPreviewServer {
    local_addr: SocketAddr,
    shutdown_tx: watch::Sender<bool>,
    task: Option<JoinHandle<()>>,
}

struct ServerState {
    bound_port: u16,
    html: Arc<str>,
    snapshot_json: Option<Arc<str>>,
    conn_timeout: Duration,
}

impl DashboardPreviewServer {
    /// Start an ephemeral loopback-only (`127.0.0.1:0`) HTTP preview server serving `html`.
    pub async fn start(html: String) -> Result<Self, StatsError> {
        Self::start_with_config(html, PreviewServerConfig::default()).await
    }

    /// Start a loopback-only (`127.0.0.1`) HTTP preview server with explicit configuration.
    pub async fn start_with_config(
        html: String,
        config: PreviewServerConfig,
    ) -> Result<Self, StatsError> {
        if html.len() > MAX_DASHBOARD_HTML_BYTES {
            return Err(StatsError::LimitExceeded {
                resource: "dashboard_html_bytes",
                observed: u64::try_from(html.len()).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_DASHBOARD_HTML_BYTES).unwrap_or(u64::MAX),
            });
        }
        if let Some(snapshot) = &config.snapshot_json {
            if snapshot.len() > MAX_DASHBOARD_HTML_BYTES {
                return Err(StatsError::LimitExceeded {
                    resource: "dashboard_snapshot_json_bytes",
                    observed: u64::try_from(snapshot.len()).unwrap_or(u64::MAX),
                    max: u64::try_from(MAX_DASHBOARD_HTML_BYTES).unwrap_or(u64::MAX),
                });
            }
        }

        let max_conns = config.max_connections.clamp(1, 256);
        let timeout_ms = config.connection_timeout_ms.clamp(100, 60_000);
        let bind_addr = SocketAddr::from((Ipv4Addr::LOCALHOST, config.port));
        let listener = TcpListener::bind(bind_addr)
            .await
            .map_err(|err| StatsError::from_io(&err))?;
        let local_addr = listener
            .local_addr()
            .map_err(|err| StatsError::from_io(&err))?;

        let state = Arc::new(ServerState {
            bound_port: local_addr.port(),
            html: Arc::from(html),
            snapshot_json: config.snapshot_json.map(Arc::from),
            conn_timeout: Duration::from_millis(timeout_ms),
        });
        let permits = Arc::new(Semaphore::new(max_conns));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let task = tokio::spawn(run_accept_loop(listener, shutdown_rx, permits, state));

        Ok(Self {
            local_addr,
            shutdown_tx,
            task: Some(task),
        })
    }

    /// Bound loopback socket address (`127.0.0.1:<port>`).
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Loopback URL (`http://127.0.0.1:<port>/`).
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/", self.local_addr.port())
    }

    /// Signal the accept loop to stop and await clean shutdown.
    pub async fn shutdown(mut self) {
        if self.shutdown_tx.send(true).is_err() {
            // Receiver already exited.
        }
        if let Some(handle) = self.task.take() {
            if handle.await.is_err() {
                // Task cancelled or exited.
            }
        }
    }
}

impl Drop for DashboardPreviewServer {
    fn drop(&mut self) {
        if self.shutdown_tx.send(true).is_err() {
            // Receiver already exited.
        }
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

trait AcceptStream {
    async fn accept_stream(&mut self) -> io::Result<TcpStream>;
}

impl AcceptStream for TcpListener {
    async fn accept_stream(&mut self) -> io::Result<TcpStream> {
        self.accept().await.map(|(stream, _peer)| stream)
    }
}

/// Classify transient `accept()` errors that affect only a single queued connection or signal
/// delivery and must not terminate the preview accept loop.
fn is_transient_accept_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        ErrorKind::Interrupted
            | ErrorKind::ConnectionReset
            | ErrorKind::ConnectionAborted
            | ErrorKind::WouldBlock
            | ErrorKind::TimedOut
    )
}

async fn run_accept_loop<L: AcceptStream>(
    mut listener: L,
    mut shutdown_rx: watch::Receiver<bool>,
    permits: Arc<Semaphore>,
    state: Arc<ServerState>,
) {
    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept_stream() => {
                match accepted {
                    Ok(stream) => {
                        let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
                            drop(stream);
                            continue;
                        };
                        let state_clone = Arc::clone(&state);
                        tokio::spawn(async move {
                            let _permit = permit;
                            handle_connection(stream, &state_clone).await;
                        });
                    }
                    Err(err) if is_transient_accept_error(&err) => {}
                    Err(_) => break,
                }
            }
        }
    }
}

async fn handle_connection(mut stream: TcpStream, state: &ServerState) {
    let request_bytes = match timeout(state.conn_timeout, read_http_headers(&mut stream)).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(ReadHeaderError::TooLarge)) => {
            write_response(
                &mut stream,
                state.conn_timeout,
                "431 Request Header Fields Too Large",
                "text/plain; charset=utf-8",
                b"request headers too large\n",
                false,
            )
            .await;
            return;
        }
        Ok(Err(ReadHeaderError::Io)) | Err(_) => return,
    };

    let Ok(header_text) = std::str::from_utf8(&request_bytes) else {
        write_response(
            &mut stream,
            state.conn_timeout,
            "400 Bad Request",
            "text/plain; charset=utf-8",
            b"invalid UTF-8 request headers\n",
            false,
        )
        .await;
        return;
    };

    let Some((header_block, _trailing)) = header_text.split_once("\r\n\r\n") else {
        write_response(
            &mut stream,
            state.conn_timeout,
            "400 Bad Request",
            "text/plain; charset=utf-8",
            b"incomplete HTTP request headers\n",
            false,
        )
        .await;
        return;
    };

    let mut lines = header_block.split("\r\n");
    let Some(request_line) = lines.next() else {
        return;
    };
    if request_line
        .bytes()
        .any(|byte| byte == b'\r' || byte == b'\n')
    {
        write_response(
            &mut stream,
            state.conn_timeout,
            "400 Bad Request",
            "text/plain; charset=utf-8",
            b"malformed request line\n",
            false,
        )
        .await;
        return;
    }
    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(raw_target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        write_response(
            &mut stream,
            state.conn_timeout,
            "400 Bad Request",
            "text/plain; charset=utf-8",
            b"malformed request line\n",
            false,
        )
        .await;
        return;
    };
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        write_response(
            &mut stream,
            state.conn_timeout,
            "505 HTTP Version Not Supported",
            "text/plain; charset=utf-8",
            b"unsupported HTTP version\n",
            false,
        )
        .await;
        return;
    }

    let mut host_header: Option<&str> = None;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if line.bytes().any(|byte| byte == b'\r' || byte == b'\n') {
            write_response(
                &mut stream,
                state.conn_timeout,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                b"malformed header line\n",
                false,
            )
            .await;
            return;
        }
        let Some((name, value)) = line.split_once(':') else {
            write_response(
                &mut stream,
                state.conn_timeout,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                b"malformed header line\n",
                false,
            )
            .await;
            return;
        };
        if !is_valid_header_name(name) {
            write_response(
                &mut stream,
                state.conn_timeout,
                "400 Bad Request",
                "text/plain; charset=utf-8",
                b"invalid header field name\n",
                false,
            )
            .await;
            return;
        }
        if name.eq_ignore_ascii_case("host") {
            if host_header.is_some() {
                write_response(
                    &mut stream,
                    state.conn_timeout,
                    "400 Bad Request",
                    "text/plain; charset=utf-8",
                    b"duplicate host header\n",
                    false,
                )
                .await;
                return;
            }
            host_header = Some(trim_http_ows(value));
        }
    }

    // DNS-rebinding defense: require a loopback Host header matching 127.0.0.1 or localhost.
    let host_ok = host_header.is_some_and(|host| is_allowed_loopback_host(host, state.bound_port));
    if !host_ok {
        write_response(
            &mut stream,
            state.conn_timeout,
            "403 Forbidden",
            "text/plain; charset=utf-8",
            b"forbidden host header\n",
            false,
        )
        .await;
        return;
    }

    let head_only = match method {
        "GET" => false,
        "HEAD" => true,
        _ => {
            write_response(
                &mut stream,
                state.conn_timeout,
                "405 Method Not Allowed",
                "text/plain; charset=utf-8",
                b"method not allowed\n",
                false,
            )
            .await;
            return;
        }
    };

    let path = raw_target
        .split_once('?')
        .map_or(raw_target, |(clean, _query)| clean);

    match path {
        "/" | "/index.html" => {
            write_response(
                &mut stream,
                state.conn_timeout,
                "200 OK",
                "text/html; charset=utf-8",
                state.html.as_bytes(),
                head_only,
            )
            .await;
        }
        "/health" => {
            write_response(
                &mut stream,
                state.conn_timeout,
                "200 OK",
                "application/json; charset=utf-8",
                br#"{"status":"ok"}"#,
                head_only,
            )
            .await;
        }
        "/api/snapshot" => {
            if let Some(snapshot) = &state.snapshot_json {
                write_response(
                    &mut stream,
                    state.conn_timeout,
                    "200 OK",
                    "application/json; charset=utf-8",
                    snapshot.as_bytes(),
                    head_only,
                )
                .await;
            } else {
                write_response(
                    &mut stream,
                    state.conn_timeout,
                    "404 Not Found",
                    "application/json; charset=utf-8",
                    br#"{"error":"snapshot not configured"}"#,
                    head_only,
                )
                .await;
            }
        }
        _ => {
            write_response(
                &mut stream,
                state.conn_timeout,
                "404 Not Found",
                "text/plain; charset=utf-8",
                b"not found\n",
                head_only,
            )
            .await;
        }
    }
}

enum ReadHeaderError {
    TooLarge,
    Io,
}

async fn read_http_headers(stream: &mut TcpStream) -> Result<Vec<u8>, ReadHeaderError> {
    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0_u8; 512];
    loop {
        let read_len = stream
            .read(&mut chunk)
            .await
            .map_err(|_| ReadHeaderError::Io)?;
        if read_len == 0 {
            break;
        }
        let slice = chunk.get(..read_len).unwrap_or_default();
        if buf.len().saturating_add(slice.len()) > MAX_HTTP_HEADER_BYTES {
            return Err(ReadHeaderError::TooLarge);
        }
        buf.extend_from_slice(slice);
        if buf.windows(4).any(|win| win == b"\r\n\r\n") {
            break;
        }
    }
    Ok(buf)
}

async fn write_response(
    stream: &mut TcpStream,
    conn_timeout: Duration,
    status: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
) {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Content-Security-Policy: {DASHBOARD_CSP}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         X-Frame-Options: DENY\r\n\
         Referrer-Policy: no-referrer\r\n\
         Cache-Control: no-store\r\n\
         X-Oms-Stats-Preview: 1\r\n\
         Connection: close\r\n\r\n",
        body.len(),
    );

    if timeout(conn_timeout, async {
        stream.write_all(header.as_bytes()).await?;
        if !head_only {
            stream.write_all(body).await?;
        }
        stream.shutdown().await
    })
    .await
    .is_err()
    {
        // Peer disconnected or timed out while receiving the response.
    }
}

/// Validate RFC 9110 §5.6.2 HTTP token (`tchar`) syntax for header field names, forbidding
/// leading/trailing whitespace before `:` per RFC 9112 §5.1.
fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

/// Strip RFC 9110 optional whitespace (`SP` / `HTAB`) around a header field value.
fn trim_http_ows(value: &str) -> &str {
    value.trim_matches(|ch: char| ch == ' ' || ch == '\t')
}

/// Strictly permit only loopback `Host` header values matching `127.0.0.1:<bound_port>` or
/// `localhost:<bound_port>` (accepting a portless `127.0.0.1` / `localhost` only when
/// `bound_port == 80`, the default HTTP port per RFC 9110 §7.2). Rejects public hostnames,
/// mismatched/missing ports on non-80 listeners, and malformed host syntax to prevent
/// DNS-rebinding attacks.
pub(crate) fn is_allowed_loopback_host(host: &str, bound_port: u16) -> bool {
    let trimmed = trim_http_ows(host);
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('@')
        || trimmed
            .bytes()
            .any(|byte| byte.is_ascii_whitespace() || byte.is_ascii_control())
    {
        return false;
    }
    let (name, effective_port) = match trimmed.rsplit_once(':') {
        Some((left, right)) => {
            if right.is_empty()
                || !right.bytes().all(|byte| byte.is_ascii_digit())
                || (right.len() > 1 && right.starts_with('0'))
            {
                return false;
            }
            let Ok(parsed_port) = right.parse::<u16>() else {
                return false;
            };
            (left, parsed_port)
        }
        None => (trimmed, 80),
    };
    if effective_port != bound_port {
        return false;
    }
    name.eq_ignore_ascii_case("127.0.0.1") || name.eq_ignore_ascii_case("localhost")
}

#[cfg(test)]
mod tests {
    use std::{
        collections::VecDeque,
        io::{self, ErrorKind},
        net::{Ipv4Addr, SocketAddr},
        sync::Arc,
        time::Duration,
    };

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        sync::{Semaphore, watch},
    };

    use super::{
        AcceptStream, ServerState, is_allowed_loopback_host, is_transient_accept_error,
        is_valid_header_name, run_accept_loop,
    };

    struct FaultInjectingListener {
        errors: VecDeque<ErrorKind>,
        inner: Option<TcpListener>,
    }

    impl AcceptStream for FaultInjectingListener {
        async fn accept_stream(&mut self) -> io::Result<TcpStream> {
            if let Some(kind) = self.errors.pop_front() {
                return Err(io::Error::new(kind, "injected accept error"));
            }
            match &self.inner {
                Some(listener) => listener.accept().await.map(|(stream, _peer)| stream),
                None => Err(io::Error::new(ErrorKind::InvalidInput, "listener closed")),
            }
        }
    }

    #[test]
    fn loopback_host_validation_requires_port_for_non_default_listeners() {
        // Default HTTP port 80 permits both portless and explicit :80 loopback hosts.
        assert!(is_allowed_loopback_host("127.0.0.1", 80));
        assert!(is_allowed_loopback_host("localhost", 80));
        assert!(is_allowed_loopback_host("LOCALHOST", 80));
        assert!(is_allowed_loopback_host("127.0.0.1:80", 80));
        assert!(is_allowed_loopback_host("localhost:80", 80));
        assert!(!is_allowed_loopback_host("127.0.0.1:8080", 80));

        // Non-80 ephemeral ports reject portless Host headers and non-canonical port syntax.
        assert!(is_allowed_loopback_host("127.0.0.1:8080", 8080));
        assert!(is_allowed_loopback_host("localhost:8080", 8080));
        assert!(!is_allowed_loopback_host("127.0.0.1", 8080));
        assert!(!is_allowed_loopback_host("localhost", 8080));
        assert!(!is_allowed_loopback_host("127.0.0.1:+8080", 8080));
        assert!(!is_allowed_loopback_host("127.0.0.1:08080", 8080));
        assert!(!is_allowed_loopback_host("127.0.0.1: 8080", 8080));
        assert!(!is_allowed_loopback_host("evil.example:8080", 8080));
    }

    #[test]
    fn header_name_validation_rejects_whitespace_and_invalid_tokens() {
        assert!(is_valid_header_name("Host"));
        assert!(is_valid_header_name("X-Custom-Header"));
        assert!(!is_valid_header_name(""));
        assert!(!is_valid_header_name("Host "));
        assert!(!is_valid_header_name(" Host"));
        assert!(!is_valid_header_name("Host\t"));
        assert!(!is_valid_header_name("Bad Header"));
    }

    #[tokio::test]
    async fn accept_loop_continues_on_transient_errors_and_exits_on_fatal_error() {
        for transient in [
            ErrorKind::Interrupted,
            ErrorKind::ConnectionReset,
            ErrorKind::ConnectionAborted,
            ErrorKind::WouldBlock,
            ErrorKind::TimedOut,
        ] {
            assert!(is_transient_accept_error(&io::Error::new(
                transient,
                "transient",
            )));
        }
        for fatal in [
            ErrorKind::InvalidInput,
            ErrorKind::PermissionDenied,
            ErrorKind::BrokenPipe,
            ErrorKind::Other,
        ] {
            assert!(!is_transient_accept_error(&io::Error::new(fatal, "fatal")));
        }

        let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(ServerState {
            bound_port: addr.port(),
            html: Arc::from("<!DOCTYPE html><html><body>ok</body></html>"),
            snapshot_json: None,
            conn_timeout: Duration::from_secs(2),
        });
        let permits = Arc::new(Semaphore::new(4));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let faulty = FaultInjectingListener {
            errors: VecDeque::from([
                ErrorKind::Interrupted,
                ErrorKind::ConnectionReset,
                ErrorKind::ConnectionAborted,
            ]),
            inner: Some(listener),
        };
        let handle = tokio::spawn(run_accept_loop(
            faulty,
            shutdown_rx,
            Arc::clone(&permits),
            Arc::clone(&state),
        ));

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let request = format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
            addr.port()
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        stream.shutdown().await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        let response_text = String::from_utf8(response).unwrap();
        assert!(response_text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(response_text.ends_with(r#"{"status":"ok"}"#));

        shutdown_tx.send(true).unwrap();
        handle.await.unwrap();

        // A non-transient accept error terminates the loop cleanly without hanging.
        let (_fatal_tx, fatal_rx) = watch::channel(false);
        let fatal_listener = FaultInjectingListener {
            errors: VecDeque::from([ErrorKind::Interrupted, ErrorKind::InvalidInput]),
            inner: None,
        };
        run_accept_loop(fatal_listener, fatal_rx, permits, state).await;
    }
}

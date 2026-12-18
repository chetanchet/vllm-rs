use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::ServerConfig;
use crate::engine::LLMEngine;
use crate::types::{
    ChatMessage, EngineError, EngineOutput, RequestId, Result, SamplingParams, TokenUsage,
};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(15);

static NEXT_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_request_id(prefix: &str) -> String {
    let n = NEXT_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = unix_seconds();
    format!("{prefix}-{ts}-{n}")
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Default)]
struct OutputBus {
    queues: HashMap<RequestId, VecDeque<EngineOutput>>,
    finished_seen: HashMap<RequestId, bool>,
}

struct SharedRuntime {
    engine: Arc<Mutex<LLMEngine>>,
    bus: Mutex<OutputBus>,
    cv: Condvar,
    config: ServerConfig,
    active_conns: AtomicUsize,
}

impl SharedRuntime {
    fn new(engine: Arc<Mutex<LLMEngine>>, config: ServerConfig) -> Self {
        Self {
            engine,
            bus: Mutex::new(OutputBus::default()),
            cv: Condvar::new(),
            config,
            active_conns: AtomicUsize::new(0),
        }
    }

    fn drain_for_request(&self, request_id: &str) -> Vec<EngineOutput> {
        let mut bus = self.bus.lock().unwrap_or_else(|e| e.into_inner());
        bus.queues
            .remove(request_id)
            .map(|q| q.into_iter().collect())
            .unwrap_or_default()
    }

    fn cleanup_request(&self, request_id: &str) {
        let mut bus = self.bus.lock().unwrap_or_else(|e| e.into_inner());
        bus.queues.remove(request_id);
        bus.finished_seen.remove(request_id);
    }

    /// Fetch pending outputs for `request_id`, stepping the shared engine if none are queued yet.
    ///
    /// Outputs emitted for *other* concurrent requests are buffered in `bus` so continuous batching
    /// never drops tokens under concurrent HTTP clients.
    fn next_outputs(&self, request_id: &str) -> Result<Vec<EngineOutput>> {
        let immediate = self.drain_for_request(request_id);
        if !immediate.is_empty() {
            return Ok(immediate);
        }

        // Try stepping the engine. Acquire engine before bus to preserve lock order.
        let (step_outputs, has_unfinished) = {
            let mut engine = self
                .engine
                .lock()
                .map_err(|_| EngineError::ServerError("engine mutex poisoned".into()))?;
            let already_ready = {
                let bus = self.bus.lock().unwrap_or_else(|e| e.into_inner());
                bus.queues.get(request_id).is_some_and(|q| !q.is_empty())
                    || bus.finished_seen.get(request_id).copied().unwrap_or(false)
            };
            if already_ready {
                (Vec::new(), engine.has_unfinished_requests())
            } else {
                let outputs = engine.step()?;
                let unfinished = engine.has_unfinished_requests();
                (outputs, unfinished)
            }
        };

        let mut mine = Vec::new();
        {
            let mut bus = self.bus.lock().unwrap_or_else(|e| e.into_inner());
            for out in step_outputs {
                if out.request_id == request_id {
                    if out.finished {
                        bus.finished_seen.insert(request_id.to_string(), true);
                    }
                    mine.push(out);
                } else {
                    if out.finished {
                        bus.finished_seen.insert(out.request_id.clone(), true);
                    }
                    bus.queues
                        .entry(out.request_id.clone())
                        .or_default()
                        .push_back(out);
                }
            }
            if let Some(q) = bus.queues.remove(request_id) {
                mine.extend(q);
            }
            self.cv.notify_all();

            if mine.is_empty() && has_unfinished {
                let (mut bus, _) = self
                    .cv
                    .wait_timeout(bus, Duration::from_millis(5))
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(q) = bus.queues.remove(request_id) {
                    mine.extend(q);
                }
            }
        }

        Ok(mine)
    }

    fn has_unfinished(&self) -> Result<bool> {
        let engine = self
            .engine
            .lock()
            .map_err(|_| EngineError::ServerError("engine mutex poisoned".into()))?;
        Ok(engine.has_unfinished_requests())
    }
}

/// Handle returned by [`Server::start_background`] for graceful shutdown.
pub struct ServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl ServerHandle {
    /// Local socket address the server is bound to.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signal the accept loop to stop accepting new connections and exit promptly.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Best-effort wake-up connection in case accept is momentarily parked.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(50));
    }

    /// Signal shutdown and wait for the server accept thread to exit.
    pub fn join(mut self) {
        self.shutdown();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }
}

/// Pure `std::net` OpenAI-compatible HTTP/1.1 server wrapping an [`LLMEngine`].
pub struct Server {
    engine: Arc<Mutex<LLMEngine>>,
    config: ServerConfig,
}

impl Server {
    /// Create a server owning an [`LLMEngine`] and using its embedded [`ServerConfig`].
    pub fn new(engine: LLMEngine) -> Self {
        let config = engine.config().server.clone();
        Self {
            engine: Arc::new(Mutex::new(engine)),
            config,
        }
    }

    /// Create a server around a shared `Arc<Mutex<LLMEngine>>` and explicit [`ServerConfig`].
    pub fn from_shared(engine: Arc<Mutex<LLMEngine>>, config: ServerConfig) -> Self {
        Self { engine, config }
    }

    /// Bind to `config.bind_addr()` and serve requests until the process exits.
    pub fn bind_and_serve(self) -> Result<()> {
        let listener = TcpListener::bind(self.config.bind_addr()).map_err(|e| {
            EngineError::ServerError(format!(
                "failed to bind {}: {e}",
                self.config.bind_addr()
            ))
        })?;
        let runtime = Arc::new(SharedRuntime::new(self.engine, self.config));
        let shutdown = Arc::new(AtomicBool::new(false));
        accept_loop(listener, runtime, shutdown);
        Ok(())
    }

    /// Bind and spawn the HTTP server on a background thread.
    pub fn start_background(self) -> Result<ServerHandle> {
        let listener = TcpListener::bind(self.config.bind_addr()).map_err(|e| {
            EngineError::ServerError(format!(
                "failed to bind {}: {e}",
                self.config.bind_addr()
            ))
        })?;
        let addr = listener.local_addr().map_err(|e| {
            EngineError::ServerError(format!("failed to read local_addr: {e}"))
        })?;
        listener.set_nonblocking(true).map_err(|e| {
            EngineError::ServerError(format!("failed to set nonblocking listener: {e}"))
        })?;

        let runtime = Arc::new(SharedRuntime::new(self.engine, self.config));
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);

        let join_handle = thread::Builder::new()
            .name("vllm-rs-http-accept".to_string())
            .spawn(move || {
                accept_loop(listener, runtime, shutdown_clone);
            })
            .map_err(|e| {
                EngineError::ServerError(format!("failed to spawn server thread: {e}"))
            })?;

        Ok(ServerHandle {
            addr,
            shutdown,
            join_handle: Some(join_handle),
        })
    }
}

fn accept_loop(listener: TcpListener, runtime: Arc<SharedRuntime>, shutdown: Arc<AtomicBool>) {
    let _ = listener.set_nonblocking(true);
    let max_conns = runtime.config.max_connections.max(1);

    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
                if runtime.active_conns.load(Ordering::Relaxed) >= max_conns {
                    let mut s = stream;
                    let _ = send_json_error(
                        &mut s,
                        503,
                        "Service Unavailable",
                        "server_error",
                        "too many concurrent connections",
                    );
                    continue;
                }
                let rt = Arc::clone(&runtime);
                rt.active_conns.fetch_add(1, Ordering::Relaxed);
                let _ = thread::spawn(move || {
                    handle_connection(stream, &rt);
                    rt.active_conns.fetch_sub(1, Ordering::Relaxed);
                });
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(_) => {
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
        }
    }
}

/// Parsed HTTP/1.1 request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }
}

#[derive(Debug)]
enum HttpParseError {
    Empty,
    BadRequest(String),
    PayloadTooLarge(String),
    Io,
}

fn read_http_request(stream: &mut TcpStream) -> std::result::Result<HttpRequest, HttpParseError> {
    let mut buf = Vec::with_capacity(4096);
    let mut temp = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_double_crlf(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(HttpParseError::BadRequest("HTTP headers too large".into()));
        }
        let n = stream.read(&mut temp).map_err(|_| HttpParseError::Io)?;
        if n == 0 {
            if buf.is_empty() {
                return Err(HttpParseError::Empty);
            }
            return Err(HttpParseError::BadRequest(
                "unexpected EOF while reading headers".into(),
            ));
        }
        buf.extend_from_slice(&temp[..n]);
    };

    let header_bytes = &buf[..header_end];
    let body_start = header_end + 4;
    let initial_body = &buf[body_start..];

    let (method, _target, path, headers) = parse_head_bytes(header_bytes)?;

    if let Some(te) = headers.get("transfer-encoding") {
        if te.to_ascii_lowercase().contains("chunked") {
            return Err(HttpParseError::BadRequest(
                "Transfer-Encoding: chunked is not supported; send Content-Length".into(),
            ));
        }
    }

    let content_length = match headers.get("content-length") {
        Some(raw) => {
            let len: usize = raw.trim().parse().map_err(|_| {
                HttpParseError::BadRequest(format!("invalid Content-Length header: {raw}"))
            })?;
            if len > MAX_BODY_BYTES {
                return Err(HttpParseError::PayloadTooLarge(format!(
                    "request body ({len} bytes) exceeds limit ({MAX_BODY_BYTES} bytes)"
                )));
            }
            len
        }
        None => 0,
    };

    let mut body = Vec::with_capacity(content_length);
    if initial_body.len() >= content_length {
        body.extend_from_slice(&initial_body[..content_length]);
    } else {
        body.extend_from_slice(initial_body);
        let remaining = content_length - body.len();
        let mut rest = vec![0u8; remaining];
        stream.read_exact(&mut rest).map_err(|_| HttpParseError::Io)?;
        body.extend_from_slice(&rest);
    }

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn parse_head_bytes(
    header_bytes: &[u8],
) -> std::result::Result<(String, String, String, HashMap<String, String>), HttpParseError> {
    let head = std::str::from_utf8(header_bytes)
        .map_err(|_| HttpParseError::BadRequest("HTTP headers must be valid UTF-8".into()))?;
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing request line".into()))?;

    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing HTTP method".into()))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing request target".into()))?
        .to_string();
    let version = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing HTTP version".into()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(HttpParseError::BadRequest(format!(
            "unsupported HTTP version: {version}"
        )));
    }
    if parts.next().is_some() {
        return Err(HttpParseError::BadRequest(
            "malformed HTTP request line".into(),
        ));
    }

    let path = target
        .split('?')
        .next()
        .unwrap_or(&target)
        .to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, val)) = line.split_once(':') else {
            return Err(HttpParseError::BadRequest(format!(
                "malformed header line: {line}"
            )));
        };
        let key = name.trim().to_ascii_lowercase();
        let value = val.trim().to_string();
        if key.is_empty() {
            return Err(HttpParseError::BadRequest("empty header name".into()));
        }
        headers.insert(key, value);
    }

    Ok((method, target, path, headers))
}

fn find_double_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|w| w == b"\r\n\r\n")
}

fn handle_connection(mut stream: TcpStream, runtime: &SharedRuntime) {
    let _ = stream.set_nonblocking(false);
    if runtime.config.request_timeout_ms > 0 {
        let timeout = Duration::from_millis(runtime.config.request_timeout_ms);
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
    }
    let _ = stream.set_nodelay(true);

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(HttpParseError::Empty) => return,
        Err(HttpParseError::BadRequest(msg)) => {
            let _ = send_json_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
        Err(HttpParseError::PayloadTooLarge(msg)) => {
            let _ = send_json_error(
                &mut stream,
                413,
                "Payload Too Large",
                "invalid_request_error",
                &msg,
            );
            return;
        }
        Err(HttpParseError::Io) => return,
    };

    if req.method == "OPTIONS" {
        let _ = send_options_response(&mut stream);
        return;
    }

    // Enforce optional Bearer authentication on /v1/* endpoints.
    if req.path.starts_with("/v1/") {
        if let Some(ref api_key) = runtime.config.api_key {
            if !api_key.is_empty() && !is_authorized(&req, api_key) {
                let _ = send_json_error(
                    &mut stream,
                    401,
                    "Unauthorized",
                    "authentication_error",
                    "Invalid or missing API key",
                );
                return;
            }
        }
    }

    match req.path.as_str() {
        "/health" => {
            if req.method != "GET" {
                let _ = send_method_not_allowed(&mut stream, "GET, OPTIONS");
                return;
            }
            handle_health(&mut stream, runtime);
        }
        "/v1/models" => {
            if req.method != "GET" {
                let _ = send_method_not_allowed(&mut stream, "GET, OPTIONS");
                return;
            }
            handle_models(&mut stream, runtime);
        }
        "/metrics" => {
            if req.method != "GET" {
                let _ = send_method_not_allowed(&mut stream, "GET, OPTIONS");
                return;
            }
            handle_metrics(&mut stream, runtime);
        }
        "/v1/completions" => {
            if req.method != "POST" {
                let _ = send_method_not_allowed(&mut stream, "POST, OPTIONS");
                return;
            }
            handle_completions(&mut stream, runtime, &req.body);
        }
        "/v1/chat/completions" => {
            if req.method != "POST" {
                let _ = send_method_not_allowed(&mut stream, "POST, OPTIONS");
                return;
            }
            handle_chat_completions(&mut stream, runtime, &req.body);
        }
        _ => {
            let _ = send_json_error(
                &mut stream,
                404,
                "Not Found",
                "invalid_request_error",
                &format!("Unknown endpoint: {}", req.path),
            );
        }
    }
}

fn is_authorized(req: &HttpRequest, expected_key: &str) -> bool {
    let Some(header) = req.header("authorization") else {
        return false;
    };
    let Some(provided) = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))
    else {
        return false;
    };
    let a = provided.trim().as_bytes();
    let b = expected_key.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn handle_health(stream: &mut TcpStream, runtime: &SharedRuntime) {
    let result = runtime.engine.lock().map(|engine| {
        let model = engine.config().model.name.clone();
        let stats = engine.stats();
        json!({
            "status": "ok",
            "model": model,
            "stats": stats,
        })
    });
    match result {
        Ok(payload) => {
            let _ = send_json_response(stream, 200, "OK", &payload);
        }
        Err(_) => {
            let _ = send_json_error(
                stream,
                500,
                "Internal Server Error",
                "server_error",
                "engine mutex poisoned",
            );
        }
    }
}

fn handle_models(stream: &mut TcpStream, runtime: &SharedRuntime) {
    let result = runtime.engine.lock().map(|engine| {
        let model_id = engine.config().model.name.clone();
        json!({
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "created": unix_seconds(),
                "owned_by": "vllm-rs",
            }],
        })
    });
    match result {
        Ok(payload) => {
            let _ = send_json_response(stream, 200, "OK", &payload);
        }
        Err(_) => {
            let _ = send_json_error(
                stream,
                500,
                "Internal Server Error",
                "server_error",
                "engine mutex poisoned",
            );
        }
    }
}

fn handle_metrics(stream: &mut TcpStream, runtime: &SharedRuntime) {
    let result = runtime.engine.lock().map(|engine| engine.prometheus_metrics());
    match result {
        Ok(body) => {
            let _ = send_raw_response(
                stream,
                200,
                "OK",
                "text/plain; version=0.0.4; charset=utf-8",
                body.as_bytes(),
            );
        }
        Err(_) => {
            let _ = send_json_error(
                stream,
                500,
                "Internal Server Error",
                "server_error",
                "engine mutex poisoned",
            );
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PromptField {
    Single(String),
    Multiple(Vec<String>),
}

impl PromptField {
    fn into_primary(self) -> std::result::Result<String, String> {
        match self {
            Self::Single(s) => Ok(s),
            Self::Multiple(mut list) => {
                if list.is_empty() {
                    Err("prompt array must not be empty".into())
                } else {
                    Ok(list.remove(0))
                }
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopField {
    Single(String),
    Multiple(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: PromptField,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    ignore_eos: bool,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    ignore_eos: bool,
}

#[allow(clippy::too_many_arguments)]
fn build_sampling_params(
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    stop: Option<StopField>,
    seed: Option<u64>,
    ignore_eos: bool,
) -> Result<SamplingParams> {
    let mut params = SamplingParams::default();
    if let Some(v) = max_tokens {
        params.max_tokens = v;
    }
    if let Some(v) = temperature {
        params.temperature = v;
    }
    if let Some(v) = top_p {
        params.top_p = v;
    }
    if let Some(v) = top_k {
        params.top_k = v;
    }
    if let Some(v) = min_p {
        params.min_p = v;
    }
    if let Some(v) = repetition_penalty {
        params.repetition_penalty = v;
    }
    if let Some(v) = presence_penalty {
        params.presence_penalty = v;
    }
    if let Some(v) = frequency_penalty {
        params.frequency_penalty = v;
    }
    if let Some(s) = stop {
        params.stop_strings = s.into_vec();
    }
    params.seed = seed;
    params.ignore_eos = ignore_eos;
    params.validate()?;
    Ok(params)
}

#[derive(Debug, Serialize)]
struct UsageJson {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    cached_tokens: usize,
}

impl From<TokenUsage> for UsageJson {
    fn from(u: TokenUsage) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            total_tokens: u.total_tokens,
            cached_tokens: u.cached_tokens,
        }
    }
}

fn handle_completions(stream: &mut TcpStream, runtime: &SharedRuntime, body: &[u8]) {
    let req: CompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let _ = send_json_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("invalid JSON body: {e}"),
            );
            return;
        }
    };

    let prompt = match req.prompt.into_primary() {
        Ok(p) => p,
        Err(msg) => {
            let _ = send_json_error(stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
    };

    let sampling = match build_sampling_params(
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repetition_penalty,
        req.presence_penalty,
        req.frequency_penalty,
        req.stop,
        req.seed,
        req.ignore_eos,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = send_engine_error(stream, &e);
            return;
        }
    };

    let req_id = next_request_id("cmpl");
    let created = unix_seconds();
    let is_stream = req.stream;

    let model_name = {
        let mut engine = match runtime.engine.lock() {
            Ok(e) => e,
            Err(_) => {
                let _ = send_json_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "server_error",
                    "engine mutex poisoned",
                );
                return;
            }
        };
        let model = req
            .model
            .unwrap_or_else(|| engine.config().model.name.clone());
        if let Err(e) = engine.add_request(Some(req_id.clone()), prompt, sampling, is_stream) {
            let _ = send_engine_error(stream, &e);
            return;
        }
        model
    };

    if is_stream {
        stream_completion(stream, runtime, &req_id, &model_name, created);
    } else {
        match wait_for_final_output(runtime, &req_id) {
            Ok(output) => {
                let finish = output
                    .finish_reason
                    .map(|r| r.as_openai_str())
                    .unwrap_or("stop");
                let payload = json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "text": output.text,
                        "logprobs": Value::Null,
                        "finish_reason": finish,
                    }],
                    "usage": UsageJson::from(output.usage),
                });
                let _ = send_json_response(stream, 200, "OK", &payload);
            }
            Err(e) => {
                abort_and_cleanup(runtime, &req_id);
                let _ = send_engine_error(stream, &e);
            }
        }
    }
}

fn handle_chat_completions(stream: &mut TcpStream, runtime: &SharedRuntime, body: &[u8]) {
    let req: ChatCompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let _ = send_json_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("invalid JSON body: {e}"),
            );
            return;
        }
    };

    if req.messages.is_empty() {
        let _ = send_json_error(
            stream,
            400,
            "Bad Request",
            "invalid_request_error",
            "messages must not be empty",
        );
        return;
    }

    let sampling = match build_sampling_params(
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repetition_penalty,
        req.presence_penalty,
        req.frequency_penalty,
        req.stop,
        req.seed,
        req.ignore_eos,
    ) {
        Ok(p) => p,
        Err(e) => {
            let _ = send_engine_error(stream, &e);
            return;
        }
    };

    let req_id = next_request_id("chatcmpl");
    let created = unix_seconds();
    let is_stream = req.stream;

    let model_name = {
        let mut engine = match runtime.engine.lock() {
            Ok(e) => e,
            Err(_) => {
                let _ = send_json_error(
                    stream,
                    500,
                    "Internal Server Error",
                    "server_error",
                    "engine mutex poisoned",
                );
                return;
            }
        };
        let model = req
            .model
            .unwrap_or_else(|| engine.config().model.name.clone());
        if let Err(e) =
            engine.add_chat_request(Some(req_id.clone()), &req.messages, sampling, is_stream)
        {
            let _ = send_engine_error(stream, &e);
            return;
        }
        model
    };

    if is_stream {
        stream_chat_completion(stream, runtime, &req_id, &model_name, created);
    } else {
        match wait_for_final_output(runtime, &req_id) {
            Ok(output) => {
                let finish = output
                    .finish_reason
                    .map(|r| r.as_openai_str())
                    .unwrap_or("stop");
                let payload = json!({
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": output.text,
                        },
                        "finish_reason": finish,
                    }],
                    "usage": UsageJson::from(output.usage),
                });
                let _ = send_json_response(stream, 200, "OK", &payload);
            }
            Err(e) => {
                abort_and_cleanup(runtime, &req_id);
                let _ = send_engine_error(stream, &e);
            }
        }
    }
}

fn wait_for_final_output(runtime: &SharedRuntime, req_id: &str) -> Result<EngineOutput> {
    let mut last_output: Option<EngineOutput> = None;
    loop {
        let outputs = runtime.next_outputs(req_id)?;
        if outputs.is_empty() {
            if !runtime.has_unfinished()? {
                break;
            }
            continue;
        }
        for out in outputs {
            let done = out.finished;
            last_output = Some(out);
            if done {
                runtime.cleanup_request(req_id);
                return Ok(last_output.expect("just assigned"));
            }
        }
    }
    runtime.cleanup_request(req_id);
    last_output.ok_or_else(|| {
        EngineError::ServerError(format!("request '{req_id}' finished with no output"))
    })
}

fn stream_completion(
    stream: &mut TcpStream,
    runtime: &SharedRuntime,
    req_id: &str,
    model_name: &str,
    created: u64,
) {
    if send_sse_headers(stream).is_err() {
        abort_and_cleanup(runtime, req_id);
        return;
    }

    loop {
        let outputs = match runtime.next_outputs(req_id) {
            Ok(o) => o,
            Err(_) => {
                abort_and_cleanup(runtime, req_id);
                let _ = send_sse_done(stream);
                return;
            }
        };
        if outputs.is_empty() {
            if !runtime.has_unfinished().unwrap_or(false) {
                break;
            }
            continue;
        }

        for out in outputs {
            if out.delta_text.is_empty() && !out.finished {
                continue;
            }
            let finish_val = if out.finished {
                json!(out
                    .finish_reason
                    .map(|r| r.as_openai_str())
                    .unwrap_or("stop"))
            } else {
                Value::Null
            };
            let chunk = json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": out.delta_text,
                    "logprobs": Value::Null,
                    "finish_reason": finish_val,
                }],
            });
            if send_sse_data(stream, &chunk).is_err() {
                abort_and_cleanup(runtime, req_id);
                return;
            }
            if out.finished {
                runtime.cleanup_request(req_id);
                let _ = send_sse_done(stream);
                return;
            }
        }
    }

    runtime.cleanup_request(req_id);
    let _ = send_sse_done(stream);
}

fn stream_chat_completion(
    stream: &mut TcpStream,
    runtime: &SharedRuntime,
    req_id: &str,
    model_name: &str,
    created: u64,
) {
    if send_sse_headers(stream).is_err() {
        abort_and_cleanup(runtime, req_id);
        return;
    }

    let mut sent_role = false;

    loop {
        let outputs = match runtime.next_outputs(req_id) {
            Ok(o) => o,
            Err(_) => {
                abort_and_cleanup(runtime, req_id);
                let _ = send_sse_done(stream);
                return;
            }
        };
        if outputs.is_empty() {
            if !runtime.has_unfinished().unwrap_or(false) {
                break;
            }
            continue;
        }

        for out in outputs {
            if out.delta_text.is_empty() && !out.finished {
                continue;
            }
            let delta = if !sent_role {
                sent_role = true;
                json!({
                    "role": "assistant",
                    "content": out.delta_text,
                })
            } else {
                json!({
                    "content": out.delta_text,
                })
            };
            let finish_val = if out.finished {
                json!(out
                    .finish_reason
                    .map(|r| r.as_openai_str())
                    .unwrap_or("stop"))
            } else {
                Value::Null
            };
            let chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_val,
                }],
            });
            if send_sse_data(stream, &chunk).is_err() {
                abort_and_cleanup(runtime, req_id);
                return;
            }
            if out.finished {
                runtime.cleanup_request(req_id);
                let _ = send_sse_done(stream);
                return;
            }
        }
    }

    if !sent_role {
        let chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant", "content": "" },
                "finish_reason": "stop",
            }],
        });
        let _ = send_sse_data(stream, &chunk);
    }

    runtime.cleanup_request(req_id);
    let _ = send_sse_done(stream);
}

fn abort_and_cleanup(runtime: &SharedRuntime, req_id: &str) {
    if let Ok(mut engine) = runtime.engine.lock() {
        let _ = engine.abort_request(req_id);
    }
    runtime.cleanup_request(req_id);
}

fn send_options_response(stream: &mut TcpStream) -> std::io::Result<()> {
    let response = concat!(
        "HTTP/1.1 204 No Content\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n",
        "Content-Length: 0\r\n",
        "Connection: close\r\n",
        "\r\n",
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

fn send_method_not_allowed(stream: &mut TcpStream, allow: &str) -> std::io::Result<()> {
    let body = serde_json::to_vec(&json!({
        "error": {
            "message": format!("Method not allowed; allowed: {allow}"),
            "type": "invalid_request_error",
            "code": 405,
        }
    }))
    .unwrap_or_default();
    let header = format!(
        "HTTP/1.1 405 Method Not Allowed\r\n\
         Content-Type: application/json\r\n\
         Allow: {allow}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

fn send_raw_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn send_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    payload: &Value,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    send_raw_response(stream, status, reason, "application/json", &body)
}

fn send_json_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    err_type: &str,
    message: &str,
) -> std::io::Result<()> {
    let payload = json!({
        "error": {
            "message": message,
            "type": err_type,
            "code": status,
        }
    });
    send_json_response(stream, status, reason, &payload)
}

fn send_engine_error(stream: &mut TcpStream, err: &EngineError) -> std::io::Result<()> {
    match err {
        EngineError::InvalidInput(m) | EngineError::InvalidConfig(m) => {
            send_json_error(stream, 400, "Bad Request", "invalid_request_error", m)
        }
        EngineError::NotFound(m) => {
            send_json_error(stream, 404, "Not Found", "invalid_request_error", m)
        }
        other => send_json_error(
            stream,
            500,
            "Internal Server Error",
            "server_error",
            &other.to_string(),
        ),
    }
}

fn send_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let header = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n",
        "Cache-Control: no-cache\r\n",
        "Access-Control-Allow-Origin: *\r\n",
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n",
        "Connection: close\r\n",
        "\r\n",
    );
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn send_sse_data(stream: &mut TcpStream, payload: &Value) -> std::io::Result<()> {
    let json_bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    stream.write_all(b"data: ")?;
    stream.write_all(&json_bytes)?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn send_sse_done(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;

    fn start_test_server(api_key: Option<String>) -> ServerHandle {
        let mut cfg = EngineConfig::tiny();
        cfg.server.host = "127.0.0.1".to_string();
        cfg.server.port = 0;
        cfg.server.api_key = api_key;
        let engine = LLMEngine::new(cfg).expect("engine should initialize");
        Server::new(engine)
            .start_background()
            .expect("server should start")
    }

    fn http_request(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).expect("connect to test server");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut raw = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\n");
        for (k, v) in headers {
            raw.push_str(&format!("{k}: {v}\r\n"));
        }
        if !body.is_empty() {
            raw.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        raw.push_str("Connection: close\r\n\r\n");
        raw.push_str(body);
        stream.write_all(raw.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let resp_str = String::from_utf8_lossy(&resp).into_owned();
        let (head, resp_body) = resp_str.split_once("\r\n\r\n").unwrap_or((&resp_str, ""));
        let status_line = head.lines().next().unwrap_or("");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        (status, head.to_string(), resp_body.to_string())
    }

    #[test]
    fn parse_head_case_insensitive() {
        let raw = b"POST /v1/completions?foo=bar HTTP/1.1\r\ncontent-type: application/json\r\nAUTHORIZATION: Bearer abc\r\nContent-Length: 2";
        let (method, target, path, headers) = parse_head_bytes(raw).expect("valid head");
        assert_eq!(method, "POST");
        assert_eq!(target, "/v1/completions?foo=bar");
        assert_eq!(path, "/v1/completions");
        assert_eq!(headers.get("content-type").map(String::as_str), Some("application/json"));
        assert_eq!(headers.get("authorization").map(String::as_str), Some("Bearer abc"));
        assert_eq!(headers.get("content-length").map(String::as_str), Some("2"));
    }

    #[test]
    fn health_models_metrics_and_errors() {
        let handle = start_test_server(None);
        let addr = handle.addr();

        let (status, headers, body) = http_request(addr, "GET", "/health", &[], "");
        assert_eq!(status, 200);
        assert!(headers.contains("Access-Control-Allow-Origin: *"));
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["model"], "vllm-rs-tiny");

        let (status, _, body) = http_request(addr, "GET", "/v1/models", &[], "");
        assert_eq!(status, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "vllm-rs-tiny");

        let (status, headers, body) = http_request(addr, "GET", "/metrics", &[], "");
        assert_eq!(status, 200);
        assert!(headers.contains("text/plain"));
        assert!(!body.is_empty());

        let (status, _, _) = http_request(addr, "OPTIONS", "/v1/completions", &[], "");
        assert_eq!(status, 204);

        let (status, _, _) = http_request(addr, "GET", "/does-not-exist", &[], "");
        assert_eq!(status, 404);

        let (status, _, _) = http_request(addr, "POST", "/health", &[], "");
        assert_eq!(status, 405);

        let (status, _, _) = http_request(
            addr,
            "POST",
            "/v1/completions",
            &[("Content-Type", "application/json")],
            "{not-json",
        );
        assert_eq!(status, 400);

        handle.join();
    }

    #[test]
    fn bearer_auth_enforcement() {
        let handle = start_test_server(Some("secret-token".to_string()));
        let addr = handle.addr();

        // /health stays accessible.
        let (status, _, _) = http_request(addr, "GET", "/health", &[], "");
        assert_eq!(status, 200);

        // /v1/* requires matching Bearer token.
        let (status, _, _) = http_request(addr, "GET", "/v1/models", &[], "");
        assert_eq!(status, 401);

        let (status, _, _) = http_request(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer wrong")],
            "",
        );
        assert_eq!(status, 401);

        let (status, _, _) = http_request(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer secret-token")],
            "",
        );
        assert_eq!(status, 200);

        handle.join();
    }

    #[test]
    fn completions_and_chat_non_stream_and_sse() {
        let handle = start_test_server(None);
        let addr = handle.addr();

        // Non-stream /v1/completions
        let req_body = json!({
            "prompt": "Hello world",
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        let (status, _, body) = http_request(
            addr,
            "POST",
            "/v1/completions",
            &[("Content-Type", "application/json")],
            &req_body,
        );
        assert_eq!(status, 200, "body: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "text_completion");
        assert!(v["choices"][0]["text"].is_string());
        assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
        assert!(v["usage"]["completion_tokens"].as_u64().unwrap() > 0);

        // Streaming /v1/completions
        let stream_body = json!({
            "prompt": "Hello",
            "max_tokens": 3,
            "stream": true
        })
        .to_string();
        let (status, headers, body) = http_request(
            addr,
            "POST",
            "/v1/completions",
            &[("Content-Type", "application/json")],
            &stream_body,
        );
        assert_eq!(status, 200);
        assert!(headers.contains("text/event-stream"));
        assert!(body.contains("data: {"));
        assert!(body.contains("data: [DONE]"));

        // Non-stream /v1/chat/completions
        let chat_body = json!({
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"}
            ],
            "max_tokens": 4,
            "stream": false
        })
        .to_string();
        let (status, _, body) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Content-Type", "application/json")],
            &chat_body,
        );
        assert_eq!(status, 200, "body: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        assert!(v["choices"][0]["message"]["content"].is_string());

        // Streaming /v1/chat/completions
        let chat_stream = json!({
            "messages": [{"role": "user", "content": "Hey"}],
            "max_tokens": 3,
            "stream": true
        })
        .to_string();
        let (status, headers, body) = http_request(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Content-Type", "application/json")],
            &chat_stream,
        );
        assert_eq!(status, 200);
        assert!(headers.contains("text/event-stream"));
        assert!(body.contains("\"object\":\"chat.completion.chunk\""));
        assert!(body.contains("\"role\":\"assistant\""));
        assert!(body.contains("data: [DONE]"));

        handle.join();
    }
}

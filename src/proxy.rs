use crate::cognitive::gate::MetacognitiveGate;
use crate::cognitive::models::{Candidate, VerbCall, WorkingMemory};
use crate::cognitive::monitor::{
    ends_at_safe_boundary, estimate_tokens, is_boilerplate_clause, StreamXmlStripper,
    SubconsciousMonitor,
};
use crate::cognitive::prompts::{build_conditioning_block_styled, inject_system_context};
use crate::cognitive::thalamus::ThalamusTurnState;
use crate::cognitive::verbs::{
    find_latest_inline_verb, format_distilled_inner_voice, format_intuition_block_with_verbs,
    format_intuition_inner_voice, format_mem_block, format_mem_inner_voice, parse_verb_tag,
};
use crate::config::AppConfig;
use crate::discovery::DiscoveredServer;
use crate::locira::{parse_http_memory, LociraClient};
use crate::minds_eye::{is_minds_eye_verb, MindsEyeClient, MindsEyeThoughtOutcome};
use crate::state::{ActivityEvent, AppState};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

fn brain_tag_complete_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<brain\b[^>]*/>").expect("valid brain tag regex"))
}

fn prior_intuition_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)<intuition\b([^>]*)>([^<—\n]+)"#).expect("valid prior intuition regex")
    })
}

fn attr_id_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?i)\bid\s*=\s*["']?(\d{1,10})"#).expect("valid attr id regex"))
}

fn attr_brain_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?i)\bbrain\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))"#)
            .expect("valid attr brain regex")
    })
}

fn noisy_prompt_blocks_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<(?:locira[_-]memory|memory[_-]context|upfront[_-]memory[_-]brief|callosa[_-]cognitive[_-]layer)\b[^>]*>.*?</(?:locira[_-]memory|memory[_-]context|upfront[_-]memory[_-]brief|callosa[_-]cognitive[_-]layer)>")
            .expect("valid noisy block regex")
    })
}

fn memory_context_block_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<memory[_-]context\b[^>]*>(.*?)</memory[_-]context>")
            .expect("valid memory-context block regex")
    })
}

fn hash_id_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"#(\d{1,10})\b").expect("valid hash id regex"))
}

fn think_close_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\[/think\]|</think>|\[/thought\]|</thought>")
            .expect("valid think close regex")
    })
}

fn find_think_close_tag(s: &str) -> Option<(usize, usize, &'static str)> {
    let m = think_close_regex().find(s)?;
    let matched = match m.as_str().to_ascii_lowercase().as_str() {
        "[/think]" => "[/THINK]",
        "</think>" => "</think>",
        "[/thought]" => "[/THOUGHT]",
        "</thought>" => "</thought>",
        _ => return None,
    };
    Some((m.start(), m.end(), matched))
}

fn partial_think_close_suffix_len(s: &str) -> usize {
    const TAGS: [&str; 4] = ["[/think]", "</think>", "[/thought]", "</thought>"];
    let bytes = s.as_bytes();
    let max_check = bytes.len().min(9);
    for len in (1..=max_check).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if !suffix.is_ascii() {
            continue;
        }
        let low: Vec<u8> = suffix.iter().map(|b| b.to_ascii_lowercase()).collect();
        if TAGS
            .iter()
            .any(|tag| tag.len() > len && tag.as_bytes().starts_with(&low))
        {
            return len;
        }
    }
    0
}

pub fn extract_latest_user_text(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        if let Some(s) = msg.get("content").and_then(Value::as_str) {
            return s.trim().to_string();
        }
        if let Some(arr) = msg.get("content").and_then(Value::as_array) {
            let mut parts = Vec::new();
            for p in arr {
                if p.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        parts.push(t);
                    }
                }
            }
            return parts.join("\n").trim().to_string();
        }
    }
    String::new()
}

pub fn strip_echoed_prefix(tok: &str, remaining_prefix: &str) -> (String, String) {
    if remaining_prefix.is_empty() || tok.is_empty() {
        return (tok.to_string(), remaining_prefix.to_string());
    }
    if let Some(rest) = tok.strip_prefix(remaining_prefix) {
        return (rest.to_string(), String::new());
    }
    if let Some(rem) = remaining_prefix.strip_prefix(tok) {
        return (String::new(), rem.to_string());
    }
    (tok.to_string(), String::new())
}

fn strip_leading_bracket_badges(mut s: &str) -> &str {
    loop {
        s = s.trim();
        if s.starts_with('[') {
            if let Some((_, rest)) = s.split_once(']') {
                s = rest.trim();
                continue;
            }
        }
        break;
    }
    s
}

fn verb_dedup_key(v: &VerbCall) -> String {
    let mut parts: Vec<String> = v
        .attrs
        .iter()
        .map(|(k, val)| format!("{k}={val}"))
        .collect();
    parts.sort();
    format!("{}:{}", v.op, parts.join("&"))
}

fn verb_dedup_key_with_brain(v: &VerbCall, item_brain_hints: &HashMap<i64, String>) -> String {
    let base = verb_dedup_key(v);
    if matches!(v.op.as_str(), "walk" | "lineage") && !v.attrs.contains_key("brains") {
        if let Some(id) = v.attrs.get("id").and_then(|s| s.parse::<i64>().ok()) {
            if let Some(brain) = item_brain_hints.get(&id) {
                return format!("{base}&resolved_brain={brain}");
            }
        }
    }
    base
}

fn extract_intuition_id_and_brain(attrs: &str) -> Option<(i64, String)> {
    let id_cap = attr_id_regex().captures(attrs)?;
    let id = id_cap.get(1)?.as_str().parse::<i64>().ok()?;
    let brain = attr_brain_regex()
        .captures(attrs)
        .and_then(|c| c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)))
        .map(|m| m.as_str().trim().to_string())
        .unwrap_or_default();
    Some((id, brain))
}

fn preseed_gate_from_messages(
    messages: &[Value],
    gate: &mut MetacognitiveGate,
    item_brain_hints: &mut HashMap<i64, String>,
) {
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        for field in ["reasoning_content", "reasoning"] {
            if let Some(r_txt) = msg.get(field).and_then(Value::as_str) {
                for cap in prior_intuition_regex().captures_iter(r_txt) {
                    let attrs = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                    if let Some((id, brain)) = extract_intuition_id_and_brain(attrs) {
                        let title = cap.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                        gate.mark_delivered(&brain, id, title);
                        if !brain.trim().is_empty() {
                            item_brain_hints.insert(id, brain.clone());
                        }
                    }
                }
            }
        }

        let Some(content) = msg.get("content").and_then(Value::as_str) else {
            continue;
        };

        for cap in prior_intuition_regex().captures_iter(content) {
            let attrs = cap.get(1).map(|m| m.as_str()).unwrap_or("");
            if let Some((id, brain)) = extract_intuition_id_and_brain(attrs) {
                let title = cap.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                gate.mark_delivered(&brain, id, title);
                if !brain.trim().is_empty() {
                    item_brain_hints.insert(id, brain.clone());
                }
            }
        }

        if role == "tool" {
            if let Ok(val) = serde_json::from_str::<Value>(content) {
                for bucket in ["warnings", "playbooks_and_rules", "memories", "beliefs"] {
                    if let Some(arr) = val.get(bucket).and_then(Value::as_array) {
                        for entry in arr {
                            if let Some(item) = parse_http_memory(entry, "") {
                                gate.mark_delivered(&item.brain, item.id, &item.title);
                                if !item.brain.trim().is_empty() {
                                    item_brain_hints.insert(item.id, item.brain.clone());
                                }
                            }
                        }
                    }
                }
            }
        }

        for cap in memory_context_block_regex().captures_iter(content) {
            let body = cap.get(1).map(|m| m.as_str()).unwrap_or("");
            for id_cap in hash_id_regex().captures_iter(body) {
                if let Ok(id) = id_cap.get(1).map(|m| m.as_str()).unwrap_or("").parse::<i64>() {
                    gate.mark_delivered("", id, "");
                }
            }
            for line in body.lines() {
                let trimmed = strip_leading_bracket_badges(
                    line.trim().trim_start_matches(['-', '*', '•']).trim(),
                );
                if trimmed.len() >= 12 && !trimmed.starts_with('<') {
                    let title_part = trimmed.split(':').next().unwrap_or(trimmed).trim();
                    if title_part.len() >= 8 {
                        gate.record_seen_title(title_part);
                    }
                }
            }
        }
    }
}

fn build_continuation_messages(
    base_messages: &[Value],
    accumulated_reasoning: &str,
    use_prefix: bool,
) -> Vec<Value> {
    if accumulated_reasoning.is_empty() {
        return base_messages.to_vec();
    }
    let mut msgs = base_messages.to_vec();
    if use_prefix {
        msgs.push(json!({
            "role": "assistant",
            "reasoning_content": accumulated_reasoning,
            "content": "",
            "prefix": true
        }));
    } else {
        msgs.push(json!({
            "role": "assistant",
            "content": format!("<think>\n{accumulated_reasoning}\n</think>")
        }));
        msgs.push(json!({
            "role": "user",
            "content": "Continue reasoning from the injected Callosa memory block in your previous <think> trace and complete your final response or tool call."
        }));
    }
    msgs
}

fn resolve_auth_header(config_key: &str, incoming_headers: &HeaderMap) -> Option<String> {
    let trimmed = config_key.trim();
    if !trimmed.is_empty() {
        return Some(format!("Bearer {trimmed}"));
    }
    for env_name in ["OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"] {
        if let Ok(val) = std::env::var(env_name) {
            if !val.trim().is_empty() {
                return Some(format!("Bearer {}", val.trim()));
            }
        }
    }
    if let Some(auth) = incoming_headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let auth_t = auth.trim();
        if !auth_t.is_empty()
            && !auth_t.eq_ignore_ascii_case("Bearer callosa")
            && !auth_t.eq_ignore_ascii_case("Bearer callosa-next")
        {
            return Some(auth_t.to_string());
        }
    }
    None
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn json_error(status: StatusCode, message: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": "proxy_error",
            "code": status.as_u16()
        }
    });
    (status, Json(body)).into_response()
}

fn sse_response(rx: mpsc::Receiver<Result<String, Infallible>>) -> Response {
    let stream = ReceiverStream::new(rx);
    let body = Body::from_stream(stream);
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp
}

fn sse_bytes_response(rx: mpsc::Receiver<Result<Bytes, Infallible>>) -> Response {
    let stream = ReceiverStream::new(rx);
    let body = Body::from_stream(stream);
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    resp.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp
}

pub async fn handle_list_models(State(state): State<AppState>) -> impl IntoResponse {
    let disc = state.inner.discovery.read().await.clone();
    let created = now_unix_secs();
    let data: Vec<Value> = disc
        .models_index
        .iter()
        .map(|(model_id, srv)| {
            let mut obj = srv
                .model_metadata
                .get(model_id)
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            obj.insert("id".to_string(), Value::String(model_id.clone()));
            obj.entry("object".to_string())
                .or_insert_with(|| Value::String("model".to_string()));
            obj.entry("created".to_string())
                .or_insert_with(|| json!(created));
            obj.entry("owned_by".to_string())
                .or_insert_with(|| Value::String(srv.engine.clone()));
            obj.insert(
                "callosa_server".to_string(),
                Value::String(srv.base_url.clone()),
            );
            Value::Object(obj)
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data
    }))
}

pub async fn handle_passthrough_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req_body): Json<Value>,
) -> Response {
    proxy_simple_post(state, headers, "completions", req_body).await
}

pub async fn handle_passthrough_embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req_body): Json<Value>,
) -> Response {
    proxy_simple_post(state, headers, "embeddings", req_body).await
}

async fn proxy_simple_post(
    state: AppState,
    headers: HeaderMap,
    path: &str,
    mut req_body: Value,
) -> Response {
    let req_model = req_body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some((srv, effective_model)) = state.resolve_upstream(req_model).await else {
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "No local or LAN LLM servers discovered yet. Start an inference server and click Rescan.",
        );
    };
    if let Some(obj) = req_body.as_object_mut() {
        obj.insert("model".to_string(), Value::String(effective_model));
    }

    let cfg = state.inner.config.read().await.clone();
    let url = format!("{}/{}", srv.base_url.trim_end_matches('/'), path);
    let mut req = state
        .inner
        .http_client
        .post(&url)
        .timeout(Duration::from_secs(600))
        .json(&req_body);
    if let Some(auth) = resolve_auth_header(&cfg.network.upstream_api_key, &headers) {
        req = req.header("Authorization", auth);
    }

    let is_stream = req_body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => return json_error(StatusCode::BAD_GATEWAY, format!("Upstream error: {e}")),
    };
    let status = upstream.status();
    if !status.is_success() {
        let text = upstream.text().await.unwrap_or_default();
        return json_error(
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            text,
        );
    }

    if is_stream {
        let mut byte_stream = upstream.bytes_stream();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(64);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => break,
                    chunk_opt = byte_stream.next() => {
                        let Some(chunk) = chunk_opt else { break };
                        if let Ok(bytes) = chunk {
                            if tx.send(Ok(bytes)).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            }
        });
        return sse_bytes_response(rx);
    }

    match upstream.json::<Value>().await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(e) => json_error(StatusCode::BAD_GATEWAY, format!("Invalid upstream JSON: {e}")),
    }
}

pub async fn handle_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req_body): Json<Value>,
) -> Response {
    let req_model = req_body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some((srv, effective_model)) = state.resolve_upstream(req_model).await else {
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "No local or LAN LLM servers discovered yet. Start an LLM server and click Rescan in Callosa.",
        );
    };

    let status_snap = state.status_payload().await;
    let cfg = status_snap.config.clone();
    let locira_opt = status_snap.discovery.locira.clone();
    let mounted_brains = status_snap.effective_mounted_brains.clone();
    let client_stream = req_body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let auth_header = resolve_auth_header(&cfg.network.upstream_api_key, &headers);
    let request_id = format!("req_{}", &Uuid::new_v4().simple().to_string()[..10]);
    let messages = req_body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let prompt_preview = extract_latest_user_text(&messages);

    let run_cognitive =
        cfg.cognitive.enabled && locira_opt.is_some() && !mounted_brains.is_empty();

    state
        .emit_activity(ActivityEvent::now(
            "request_start",
            &request_id,
            &effective_model,
            if prompt_preview.is_empty() {
                format!("Request -> {}", srv.label)
            } else {
                prompt_preview.chars().take(120).collect()
            },
            json!({
                "server": srv.base_url,
                "cognitive": run_cognitive,
                "stream": client_stream,
                "brains": mounted_brains,
            }),
        ))
        .await;

    if !run_cognitive {
        return handle_passthrough_chat(
            state,
            srv,
            effective_model,
            req_body,
            auth_header,
            client_stream,
            request_id,
        )
        .await;
    }

    let locira_url = locira_opt.expect("checked above").url;
    if client_stream {
        let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(128);
        let state_bg = state.clone();
        tokio::spawn(async move {
            let mut collector = NonStreamCollector::new(effective_model.clone());
            let tx_watch = tx.clone();
            let result = tokio::select! {
                biased;
                _ = tx_watch.closed() => Ok(()),
                res = execute_cognitive_stream(
                    &state_bg,
                    &srv,
                    &effective_model,
                    &req_body,
                    auth_header.as_deref(),
                    &locira_url,
                    &mounted_brains,
                    &request_id,
                    Some(&tx),
                    &mut collector,
                ) => res,
            };

            if !tx.is_closed() {
                if let Err(err_msg) = result {
                    let err_chunk = json!({
                        "error": { "message": err_msg, "type": "proxy_error" }
                    });
                    let _ = tx.send(Ok(format!("data: {err_chunk}\n\n"))).await;
                }
                let _ = tx.send(Ok("data: [DONE]\n\n".to_string())).await;
            }
        });
        return sse_response(rx);
    }

    let mut collector = NonStreamCollector::new(effective_model.clone());
    match execute_cognitive_stream(
        &state,
        &srv,
        &effective_model,
        &req_body,
        auth_header.as_deref(),
        &locira_url,
        &mounted_brains,
        &request_id,
        None,
        &mut collector,
    )
    .await
    {
        Ok(()) => (StatusCode::OK, Json(collector.into_response_json())).into_response(),
        Err(err_msg) => json_error(StatusCode::BAD_GATEWAY, err_msg),
    }
}

async fn handle_passthrough_chat(
    state: AppState,
    srv: DiscoveredServer,
    effective_model: String,
    mut req_body: Value,
    auth_header: Option<String>,
    client_stream: bool,
    request_id: String,
) -> Response {
    let t0 = Instant::now();
    if let Some(obj) = req_body.as_object_mut() {
        obj.insert("model".to_string(), Value::String(effective_model.clone()));
    }
    let url = format!("{}/chat/completions", srv.base_url.trim_end_matches('/'));
    let mut req = state
        .inner
        .http_client
        .post(&url)
        .timeout(Duration::from_secs(600))
        .json(&req_body);
    if let Some(auth) = auth_header {
        req = req.header("Authorization", auth);
    }

    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("Upstream request failed: {e}");
            state
                .emit_activity(ActivityEvent::now(
                    "error",
                    &request_id,
                    &effective_model,
                    &msg,
                    json!({}),
                ))
                .await;
            return json_error(StatusCode::BAD_GATEWAY, msg);
        }
    };

    let status = upstream.status();
    if !status.is_success() {
        let err_text = upstream.text().await.unwrap_or_default();
        state
            .emit_activity(ActivityEvent::now(
                "error",
                &request_id,
                &effective_model,
                format!("Upstream HTTP {status}"),
                json!({ "body": err_text.chars().take(200).collect::<String>() }),
            ))
            .await;
        return json_error(
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            err_text,
        );
    }

    if client_stream {
        let mut byte_stream = upstream.bytes_stream();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(64);
        let state_bg = state.clone();
        let model_bg = effective_model.clone();
        let req_id_bg = request_id.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = tx.closed() => break,
                    item_opt = byte_stream.next() => {
                        let Some(item) = item_opt else { break };
                        if let Ok(bytes) = item {
                            if tx.send(Ok(bytes)).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            }
            let elapsed = (t0.elapsed().as_secs_f64() * 1000.0).round();
            state_bg
                .emit_activity(ActivityEvent::now(
                    "request_done",
                    &req_id_bg,
                    &model_bg,
                    format!("Pass-through completed in {elapsed} ms"),
                    json!({ "wall_clock_ms": elapsed, "cognitive": false }),
                ))
                .await;
        });
        return sse_bytes_response(rx);
    }

    match upstream.json::<Value>().await {
        Ok(val) => {
            let elapsed = (t0.elapsed().as_secs_f64() * 1000.0).round();
            state
                .emit_activity(ActivityEvent::now(
                    "request_done",
                    &request_id,
                    &effective_model,
                    format!("Pass-through completed in {elapsed} ms"),
                    json!({ "wall_clock_ms": elapsed, "cognitive": false }),
                ))
                .await;
            (StatusCode::OK, Json(val)).into_response()
        }
        Err(e) => json_error(StatusCode::BAD_GATEWAY, format!("Upstream JSON error: {e}")),
    }
}

struct NonStreamCollector {
    id: String,
    created: u64,
    model: String,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<Value>,
    finish_reason: String,
    usage: Option<Value>,
}

impl NonStreamCollector {
    fn new(model: String) -> Self {
        Self {
            id: format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..12]),
            created: now_unix_secs(),
            model,
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: "stop".to_string(),
            usage: None,
        }
    }

    fn ingest_chunk(&mut self, chunk: &Value) {
        if let Some(id) = chunk.get("id").and_then(Value::as_str) {
            self.id = id.to_string();
        }
        if let Some(c) = chunk.get("created").and_then(Value::as_u64) {
            self.created = c;
        }
        if let Some(m) = chunk.get("model").and_then(Value::as_str) {
            self.model = m.to_string();
        }
        if let Some(u) = chunk.get("usage") {
            if u.is_object() {
                self.usage = Some(u.clone());
            }
        }
        let Some(c0) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        else {
            return;
        };
        if let Some(fr) = c0.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = fr.to_string();
        }
        let Some(delta) = c0.get("delta") else { return };
        if let Some(r) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
        {
            self.reasoning_content.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            self.content.push_str(c);
        }
        if let Some(tc_arr) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tc_arr {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if idx >= 128 {
                    continue;
                }
                while self.tool_calls.len() <= idx {
                    self.tool_calls.push(json!({
                        "id": "",
                        "type": "function",
                        "function": { "name": "", "arguments": "" }
                    }));
                }
                let entry = &mut self.tool_calls[idx];
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        entry["id"] = Value::String(id.to_string());
                    }
                }
                if let Some(t) = tc.get("type").and_then(Value::as_str) {
                    entry["type"] = Value::String(t.to_string());
                }
                if let Some(func) = tc.get("function").and_then(Value::as_object) {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        let cur = entry["function"]["name"].as_str().unwrap_or("").to_string();
                        entry["function"]["name"] = Value::String(format!("{cur}{name}"));
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        let cur = entry["function"]["arguments"]
                            .as_str()
                            .unwrap_or("")
                            .to_string();
                        entry["function"]["arguments"] = Value::String(format!("{cur}{args}"));
                    }
                }
            }
        }
    }

    fn into_response_json(self) -> Value {
        let mut msg = json!({
            "role": "assistant",
            "content": self.content,
        });
        if !self.reasoning_content.is_empty() {
            msg["reasoning_content"] = Value::String(self.reasoning_content);
        }
        if !self.tool_calls.is_empty() {
            msg["tool_calls"] = Value::Array(self.tool_calls);
        }
        let mut out = json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": self.finish_reason,
            }]
        });
        if let Some(usage) = self.usage {
            out["usage"] = usage;
        }
        out
    }
}

async fn emit_downstream_chunk(
    tx: Option<&mpsc::Sender<Result<String, Infallible>>>,
    collector: &mut NonStreamCollector,
    chunk: Value,
) -> bool {
    collector.ingest_chunk(&chunk);
    if let Some(sender) = tx {
        let line = format!("data: {chunk}\n\n");
        if sender.send(Ok(line)).await.is_err() {
            return false;
        }
    }
    true
}

fn filter_downstream_chunk(
    mut chunk: Value,
    reasoning_stripper: &mut StreamXmlStripper,
    content_stripper: &mut StreamXmlStripper,
) -> Option<Value> {
    let Some(c0) = chunk
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .and_then(|arr| arr.first_mut())
    else {
        return Some(chunk);
    };
    let has_finish = c0
        .get("finish_reason")
        .map(|v| !v.is_null())
        .unwrap_or(false);
    let Some(delta) = c0.get_mut("delta").and_then(Value::as_object_mut) else {
        return Some(chunk);
    };

    let has_tool_calls = delta
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    let r_src = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Some(r_val) = r_src {
        let cleaned = reasoning_stripper.push(&r_val);
        if delta.contains_key("reasoning_content") {
            delta.insert("reasoning_content".to_string(), Value::String(cleaned.clone()));
        }
        if delta.contains_key("reasoning") {
            delta.insert("reasoning".to_string(), Value::String(cleaned));
        }
    }

    if let Some(c_val) = delta.get("content").and_then(Value::as_str) {
        let cleaned = content_stripper.push(c_val);
        delta.insert("content".to_string(), Value::String(cleaned));
    }

    let r_empty = delta
        .get("reasoning_content")
        .and_then(Value::as_str)
        .map(str::is_empty)
        .unwrap_or(true)
        && delta
            .get("reasoning")
            .and_then(Value::as_str)
            .map(str::is_empty)
            .unwrap_or(true);
    let c_empty = delta
        .get("content")
        .and_then(Value::as_str)
        .map(str::is_empty)
        .unwrap_or(true);
    let has_role = delta.contains_key("role");

    if r_empty && c_empty && !has_tool_calls && !has_finish && !has_role {
        return None;
    }
    Some(chunk)
}

struct ScanOutcome {
    clause_index: usize,
    clause: String,
    cands: Vec<Candidate>,
    routed_brains: Vec<String>,
    minds_eye: Option<MindsEyeThoughtOutcome>,
    lat_ms: f64,
}

fn clean_minds_eye_goal(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.to_ascii_lowercase().starts_with("[kanban]") {
        return String::new();
    }
    let cut = trimmed
        .find("<memory-context>")
        .unwrap_or(trimmed.len());
    trimmed[..cut].trim().chars().take(220).collect()
}

fn update_sticky_brains(sticky: &mut Vec<String>, cands: &[Candidate]) {
    for c in cands {
        if c.similarity < 0.30 {
            continue;
        }
        let b = c.item.brain.trim();
        if b.is_empty() || b.eq_ignore_ascii_case("core") {
            continue;
        }
        if !sticky.iter().any(|x| x == b) {
            sticky.push(b.to_string());
            if sticky.len() > 2 {
                sticky.remove(0);
            }
        }
    }
}

struct ScanTask(tokio::task::JoinHandle<ScanOutcome>);

impl ScanTask {
    async fn finish(mut self) -> Result<ScanOutcome, tokio::task::JoinError> {
        (&mut self.0).await
    }
}

impl Drop for ScanTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_scan_outcome(
    state: &AppState,
    locira: &LociraClient,
    cfg: &AppConfig,
    mounted_brains: &[String],
    gate: &mut MetacognitiveGate,
    thalamus_turn: &mut ThalamusTurnState,
    wm: &mut WorkingMemory,
    item_brain_hints: &mut HashMap<i64, String>,
    minds_eye_seen: &mut HashSet<(String, bool)>,
    minds_eye_injections: &mut usize,
    task_goal: &str,
    request_id: &str,
    effective_model: &str,
    accumulated_reasoning: &str,
    tok_offset: isize,
    out: ScanOutcome,
    intuitions_count: &mut usize,
) -> Option<String> {
    let mut minds_eye_inj: Option<String> = None;
    let mut minds_eye_fault = false;
    if let Some(me) = out.minds_eye.as_ref() {
        let key = (me.scenario.clone(), me.fault_detected);
        let under_cap = *minds_eye_injections < cfg.minds_eye.max_injections_per_turn;
        let should_fire = me.fire
            && under_cap
            && !minds_eye_seen.contains(&key)
            && (me.fault_detected || cfg.minds_eye.inject_on_verified);
        if should_fire {
            minds_eye_seen.insert(key);
            *minds_eye_injections += 1;
            *intuitions_count += 1;
            minds_eye_fault = me.fault_detected;
            let inj = if cfg.cognitive.injection_style.eq_ignore_ascii_case("inner_voice") {
                format!("\n\n{}", me.inner_voice)
            } else {
                format!("\n{}\n\n", me.intuition_block)
            };
            gate.last_interrupt_token =
                estimate_tokens(&format!("{accumulated_reasoning}{inj}")) as isize;
            state
                .emit_activity(ActivityEvent::now(
                    "minds_eye",
                    request_id,
                    effective_model,
                    format!(
                        "Mind's Eye [{}] {} (fault={}, kind={}, {:.1}ms)",
                        me.domain, me.scenario, me.fault_detected, me.active_kind, me.lat_ms
                    ),
                    json!({
                        "domain": me.domain,
                        "scenario": me.scenario,
                        "fault_detected": me.fault_detected,
                        "fault_codes": me.fault_codes,
                        "active_kind": me.active_kind,
                        "rho": me.rho,
                        "latency_ms": (me.lat_ms * 10.0).round() / 10.0,
                    }),
                ))
                .await;
            minds_eye_inj = Some(inj);
            if minds_eye_fault {
                return minds_eye_inj;
            }
        }
    }

    let decision = gate.evaluate_preview(&out.cands, wm, tok_offset, out.lat_ms);
    let thalamus_allowed = !cfg.thalamus.mode.eq_ignore_ascii_case("off")
        && !matches!(
            decision.reason.as_str(),
            "budget" | "cooldown" | "dedup" | "no_candidates"
        );
    let scored_cands: Vec<Candidate> = if thalamus_allowed {
        out.cands
            .iter()
            .cloned()
            .map(|c| gate.score_candidate(c, wm))
            .collect()
    } else {
        Vec::new()
    };
    let t_dec = if thalamus_allowed {
        Some(
            state
                .inner
                .thalamus
                .evaluate(
                    &cfg.thalamus,
                    thalamus_turn,
                    task_goal,
                    &out.clause,
                    &scored_cands,
                    &decision,
                    out.clause_index,
                )
                .await,
        )
    } else {
        None
    };

    let top_ratio = decision
        .winner
        .as_ref()
        .map(|w| (w.normalized_ratio * 1000.0).round() / 1000.0)
        .unwrap_or(0.0);

    let mut scan_meta = json!({
        "clause_index": out.clause_index,
        "decision": decision.reason,
        "ratio": top_ratio,
        "latency_ms": (out.lat_ms * 10.0).round() / 10.0,
        "routed_brains": out.routed_brains,
    });
    if let (Some(td), Some(obj)) = (t_dec.as_ref(), scan_meta.as_object_mut()) {
        if let Some(tel) = td.to_telemetry().as_object() {
            for (k, v) in tel {
                obj.insert(k.clone(), v.clone());
            }
        }
    }

    state
        .emit_activity(ActivityEvent::now(
            "scan",
            request_id,
            effective_model,
            format!(
                "Clause #{}: {} (ρ={top_ratio:.2}, {:.1}ms)",
                out.clause_index,
                t_dec
                    .as_ref()
                    .map(|d| d.reason.as_str())
                    .unwrap_or(&decision.reason),
                out.lat_ms
            ),
            scan_meta,
        ))
        .await;

    let th_active = t_dec.as_ref().map(|d| {
        matches!(d.mode.as_str(), "tier1" | "tier2" | "cascade")
    }).unwrap_or(false);

    if th_active {
        if let Some(ref td) = t_dec {
            if td.fire {
                if let Some(ref nudge) = td.wrap_up_nudge {
                    *intuitions_count += 1;
                    gate.turn_interrupt_count += 1;
                    let inj = format!("\n\n{nudge}");
                    gate.last_interrupt_token =
                        estimate_tokens(&format!("{accumulated_reasoning}{inj}")) as isize;
                    state
                        .emit_activity(ActivityEvent::now(
                            "intuition",
                            request_id,
                            effective_model,
                            format!("WRAP_UP nudge ({})", td.reason),
                            json!({ "kind": "wrap_up", "reason": td.reason }),
                        ))
                        .await;
                    return Some(inj);
                }
            }
        }
    }

    let winner = if th_active {
        t_dec
            .as_ref()
            .filter(|d| d.fire)
            .and_then(|d| d.winner.clone())
    } else if decision.fire {
        decision.winner
    } else {
        None
    };

    if let Some(winner) = winner {
        *intuitions_count += 1;
        let w_item = winner.item;
        gate.mark_delivered(&w_item.brain, w_item.id, &w_item.title);
        gate.turn_interrupt_count += 1;
        if !w_item.brain.trim().is_empty() {
            item_brain_hints.insert(w_item.id, w_item.brain.clone());
        }
        wm.record_memory(
            &w_item,
            "subconscious",
            cfg.monitor.max_entity_anchors.max(4),
        );
        let inj = if cfg.cognitive.injection_style.eq_ignore_ascii_case("inner_voice") {
            let link = if cfg.cognitive.enable_conscious_verbs {
                let link_brains: Vec<String> = if !w_item.brain.trim().is_empty() {
                    vec![w_item.brain.clone()]
                } else {
                    mounted_brains.to_vec()
                };
                locira.top_linked_neighbor_with_id(w_item.id, &link_brains).await
            } else {
                None
            };
            if let Some((_, _, nb_id)) = link.as_ref() {
                if !w_item.brain.trim().is_empty() {
                    item_brain_hints.insert(*nb_id, w_item.brain.clone());
                }
            }
            let link_ref = link.as_ref().map(|(l, t, _)| (l.as_str(), t.as_str()));
            let thought = if let Some(whisper) = t_dec
                .as_ref()
                .and_then(|d| d.distilled_whisper.as_deref())
            {
                format_distilled_inner_voice(
                    whisper,
                    w_item.id,
                    link_ref,
                    &cfg.cognitive.inner_voice_prompt_mode,
                )
            } else {
                let use_conv = t_dec
                    .as_ref()
                    .map(|d| d.literal_fallback_used)
                    .unwrap_or(false)
                    || cfg
                        .cognitive
                        .inner_voice_format
                        .eq_ignore_ascii_case("conversational");
                format_intuition_inner_voice(
                    &w_item,
                    cfg.gate.whisper_max_tokens,
                    &cfg.cognitive.inner_voice_prompt_mode,
                    link_ref,
                    use_conv,
                )
            };
            format!("\n\n{thought}")
        } else {
            let block = format_intuition_block_with_verbs(
                &w_item,
                cfg.gate.whisper_max_tokens,
                cfg.cognitive.enable_conscious_verbs,
            );
            format!("\n{block}\n\n")
        };
        gate.last_interrupt_token =
            estimate_tokens(&format!("{accumulated_reasoning}{inj}")) as isize;
        locira.fire_telemetry(
            "intuition",
            json!({ "id": w_item.id, "region": w_item.region }),
        );
        state
            .emit_activity(ActivityEvent::now(
                "intuition",
                request_id,
                effective_model,
                format!(
                    "#{} [{}] {} (ρ={top_ratio:.2})",
                    w_item.id, w_item.region, w_item.title
                ),
                json!({
                    "id": w_item.id,
                    "region": w_item.region,
                    "brain": w_item.brain,
                    "ratio": top_ratio,
                }),
            ))
            .await;
        if let Some(me_inj) = minds_eye_inj {
            return Some(format!("{me_inj}{inj}"));
        }
        return Some(inj);
    }
    let _ = minds_eye_fault;
    minds_eye_inj
}

#[allow(clippy::too_many_arguments)]
async fn execute_conscious_verb(
    state: &AppState,
    locira: &LociraClient,
    minds_eye: Option<&MindsEyeClient>,
    cfg: &AppConfig,
    mounted_brains: &[String],
    item_brain_hints: &mut HashMap<i64, String>,
    seen_verbs: &mut HashSet<String>,
    sticky_brains: &[String],
    last_routed_brains: &[String],
    wm: &mut WorkingMemory,
    gate: &mut MetacognitiveGate,
    request_id: &str,
    effective_model: &str,
    is_inner_voice: bool,
    verb: &VerbCall,
) -> String {
    let mem_block = if is_minds_eye_verb(&verb.op) {
        if let Some(me) = minds_eye {
            let text = match me.execute_verb(&verb.raw_tag).await {
                Some(res) => res.inner_voice,
                None => format!("Mind's Eye sidecar unavailable for {}.", verb.op),
            };
            state
                .emit_activity(ActivityEvent::now(
                    "verb",
                    request_id,
                    effective_model,
                    format!("{} -> minds_eye", verb.raw_tag),
                    json!({ "op": verb.op, "source": "minds_eye" }),
                ))
                .await;
            if is_inner_voice {
                text
            } else {
                format!("<mem op=\"{}\">{text}</mem>", verb.op)
            }
        } else {
            format!("<mem op=\"{}\">Mind's Eye is disabled.</mem>", verb.op)
        }
    } else if verb.op == "scratchpad" {
        let act = verb
            .attrs
            .get("action")
            .map(String::as_str)
            .unwrap_or("set");
        let key = verb
            .attrs
            .get("key")
            .map(String::as_str)
            .unwrap_or("note");
        let val = verb.attrs.get("value").map(String::as_str).unwrap_or("");
        wm.apply_scratchpad(act, key, val);
        state
            .emit_activity(ActivityEvent::now(
                "verb",
                request_id,
                effective_model,
                format!("<brain op=\"scratchpad\" key=\"{key}\"/>"),
                json!({ "op": "scratchpad", "key": key }),
            ))
            .await;
        if is_inner_voice {
            format_mem_inner_voice(
                "scratchpad",
                &[],
                &format!("updated {key}"),
                cfg.gate.mem_max_tokens,
            )
        } else {
            format!("<mem op=\"scratchpad\">updated {key}</mem>")
        }
    } else {
        let effective_brains: Vec<String> =
            if matches!(verb.op.as_str(), "walk" | "lineage") && !verb.attrs.contains_key("brains") {
                let target_id = verb
                    .attrs
                    .get("id")
                    .and_then(|s| s.parse::<i64>().ok())
                    .filter(|&id| id > 0);
                if let Some(origin_brain) = target_id.and_then(|id| item_brain_hints.get(&id)) {
                    vec![origin_brain.clone()]
                } else {
                    let mut ordered: Vec<String> = Vec::with_capacity(mounted_brains.len());
                    for b in sticky_brains {
                        if !ordered.iter().any(|x| x == b) {
                            ordered.push(b.clone());
                        }
                    }
                    for b in last_routed_brains {
                        if !ordered.iter().any(|x| x == b) {
                            ordered.push(b.clone());
                        }
                    }
                    if mounted_brains.iter().any(|b| b == "core")
                        && !ordered.iter().any(|x| x == "core")
                    {
                        ordered.push("core".to_string());
                    }
                    for b in mounted_brains {
                        if !ordered.iter().any(|x| x == b) {
                            ordered.push(b.clone());
                        }
                    }
                    ordered
                }
            } else {
                mounted_brains.to_vec()
            };
        let (items, note) = locira
            .execute_verb(verb, &effective_brains)
            .await
            .unwrap_or_else(|e| (Vec::new(), e));
        for it in &items {
            if !it.brain.trim().is_empty() {
                item_brain_hints.insert(it.id, it.brain.clone());
            }
            wm.record_memory(it, "conscious", cfg.monitor.max_entity_anchors.max(4));
            gate.mark_delivered(&it.brain, it.id, &it.title);
        }
        seen_verbs.insert(verb_dedup_key_with_brain(verb, item_brain_hints));
        state
            .emit_activity(ActivityEvent::now(
                "verb",
                request_id,
                effective_model,
                format!("{} -> {} hit(s)", verb.raw_tag, items.len()),
                json!({ "op": verb.op, "hits": items.len(), "brains": effective_brains }),
            ))
            .await;
        if is_inner_voice {
            format_mem_inner_voice(&verb.op, &items, &note, cfg.gate.mem_max_tokens)
        } else {
            format_mem_block(&verb.op, &items, &note, cfg.gate.mem_max_tokens)
        }
    };
    if is_inner_voice {
        format!("\n\n{mem_block}")
    } else {
        format!("\n{mem_block}\n\n")
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_cognitive_stream(
    state: &AppState,
    srv: &DiscoveredServer,
    effective_model: &str,
    req_body: &Value,
    auth_header: Option<&str>,
    locira_url: &str,
    mounted_brains: &[String],
    request_id: &str,
    tx: Option<&mpsc::Sender<Result<String, Infallible>>>,
    collector: &mut NonStreamCollector,
) -> Result<(), String> {
    let t_start = Instant::now();
    let cfg = state.inner.config.read().await.clone();
    let raw_messages = req_body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let prompt_text = extract_latest_user_text(&raw_messages);
    let clean_anchor_prompt = noisy_prompt_blocks_regex()
        .replace_all(&prompt_text, " ")
        .trim()
        .to_string();
    let anchor_seed = if clean_anchor_prompt.is_empty() {
        "Agent task".to_string()
    } else {
        clean_anchor_prompt
    };

    let mut wm = WorkingMemory::from_prompt(&anchor_seed, mounted_brains);
    let mut gate = MetacognitiveGate::new(cfg.gate.clone());
    let mut thalamus_turn = ThalamusTurnState::default();
    let mut item_brain_hints: HashMap<i64, String> = HashMap::new();
    preseed_gate_from_messages(&raw_messages, &mut gate, &mut item_brain_hints);

    let mut monitor = SubconsciousMonitor::new(cfg.monitor.clone());
    let mut mimicry_reasoning_stripper = StreamXmlStripper::mimicry_only();
    let mut mimicry_content_stripper = StreamXmlStripper::mimicry_only();
    let mut downstream_reasoning_stripper = StreamXmlStripper::new();
    let mut downstream_content_stripper = StreamXmlStripper::new();
    let mut seen_verbs: HashSet<String> = HashSet::new();
    let mut sticky_brains: Vec<String> = Vec::new();
    let mut last_routed_brains: Vec<String> = Vec::new();

    let locira = LociraClient::new(
        state.inner.http_client.clone(),
        locira_url.to_string(),
        cfg.cognitive.enable_locira_telemetry,
    )
    .with_brain_catalog(state.locira_brains().await);

    let minds_eye_client = if cfg.minds_eye.enabled {
        let me_url = if cfg.minds_eye.url.trim().is_empty() {
            locira_url.to_string()
        } else {
            cfg.minds_eye.url.clone()
        };
        Some(MindsEyeClient::new(
            state.inner.http_client.clone(),
            me_url,
            cfg.minds_eye.timeout_ms,
        ))
    } else {
        None
    };
    let mut minds_eye_seen: HashSet<(String, bool)> = HashSet::new();
    let mut minds_eye_injections = 0usize;
    let minds_eye_goal = clean_minds_eye_goal(&prompt_text);
    if let Some(me_init) = minds_eye_client.clone() {
        if !minds_eye_goal.is_empty() {
            let init_prompt = minds_eye_goal.clone();
            tokio::spawn(async move {
                let _ = me_init.post_thought(&init_prompt, &init_prompt, 0).await;
            });
        }
    }

    let is_inner_voice = cfg.cognitive.injection_style.eq_ignore_ascii_case("inner_voice");
    let emit_injected_downstream = if is_inner_voice {
        cfg.cognitive.echo_inner_voice_downstream
    } else {
        !cfg.cognitive.hide_injected_xml_downstream
    };
    let wm_json = wm.compact_json(1100);
    let cond_block = build_conditioning_block_styled(
        cfg.cognitive.enable_subconscious,
        cfg.cognitive.enable_conscious_verbs,
        &wm_json,
        &cfg.cognitive.injection_style,
        &cfg.cognitive.inner_voice_prompt_mode,
    );
    let base_messages = inject_system_context(&raw_messages, &cond_block);

    let max_segments = 1
        + if cfg.cognitive.enable_conscious_verbs {
            cfg.gate.max_conscious_calls
        } else {
            0
        }
        + if cfg.cognitive.enable_subconscious {
            cfg.gate.max_subconscious_interrupts
        } else {
            0
        };

    let cont_mode = cfg.cognitive.continuation_mode.to_ascii_lowercase();
    let mut use_prefix = matches!(cont_mode.as_str(), "auto" | "prefix");
    let mut use_cache_prompt = cfg.cognitive.cache_prompt;

    let mut accumulated_reasoning = String::new();
    let mut scans_count = 0usize;
    let mut intuitions_count = 0usize;
    let mut conscious_calls = 0usize;
    let mut clause_index = 0usize;
    let mut used_inline_think = false;
    let upstream_url = format!("{}/chat/completions", srv.base_url.trim_end_matches('/'));

    for seg_idx in 0..max_segments {
        let allow_interrupt = seg_idx + 1 < max_segments;
        let mut pending_injection_text: Option<String> = None;

        for _attempt in 0..2 {
            let seg_messages =
                build_continuation_messages(&base_messages, &accumulated_reasoning, use_prefix);
            let mut upstream_body = req_body.clone();
            if let Some(obj) = upstream_body.as_object_mut() {
                obj.insert("model".to_string(), Value::String(effective_model.to_string()));
                obj.insert("messages".to_string(), Value::Array(seg_messages));
                obj.insert("stream".to_string(), Value::Bool(true));
                if use_cache_prompt && !obj.contains_key("cache_prompt") {
                    obj.insert("cache_prompt".to_string(), Value::Bool(true));
                }
            }

            let mut req = state
                .inner
                .http_client
                .post(&upstream_url)
                .timeout(Duration::from_secs(600))
                .json(&upstream_body);
            if let Some(auth) = auth_header {
                req = req.header("Authorization", auth);
            }

            let resp = req
                .send()
                .await
                .map_err(|e| format!("Upstream connection failed: {e}"))?;
            let status = resp.status();
            if matches!(status.as_u16(), 400 | 422)
                && cont_mode == "auto"
                && (use_prefix || use_cache_prompt)
            {
                use_prefix = false;
                use_cache_prompt = false;
                continue;
            }
            if !status.is_success() {
                let err_txt = resp.text().await.unwrap_or_default();
                return Err(format!("Upstream HTTP {status}: {err_txt}"));
            }

            let mut segment_reasoning = String::new();
            let mut verb_scan_pos: usize = 0;
            let mut in_reasoning = true;
            let mut in_think_content = false;
            let mut pending_open_think_tag = false;
            let mut saw_output_phase = false;
            let is_mistral_like = effective_model.to_ascii_lowercase().contains("mistral");
            let mut assume_prefixed_think_content =
                seg_idx > 0 && use_prefix && (used_inline_think || is_mistral_like);
            let mut prefixed_think_buf = String::new();
            let mut remaining_echo_prefix = if seg_idx > 0 && use_prefix {
                accumulated_reasoning.clone()
            } else {
                String::new()
            };

            let byte_stream = resp.bytes_stream();
            tokio::pin!(byte_stream);
            let mut byte_buf: Vec<u8> = Vec::new();
            let mut stream_eof = false;
            let mut abort_segment = false;
            let mut in_flight_scan: Option<ScanTask> = None;
            let mut deferred_injection: Option<String> = None;
            let mut deferred_chars_seen: usize = 0;

            'stream_loop: loop {
                let has_in_flight = in_flight_scan.is_some();
                let scan_fut = async {
                    match in_flight_scan.as_mut() {
                        Some(task) => Some((&mut task.0).await),
                        None => std::future::pending().await,
                    }
                };

                tokio::select! {
                    biased;
                    scan_res = scan_fut, if has_in_flight => {
                        in_flight_scan = None;
                        if allow_interrupt && !saw_output_phase {
                            if let Some(Ok(out)) = scan_res {
                                update_sticky_brains(&mut sticky_brains, &out.cands);
                                if !out.routed_brains.is_empty() {
                                    last_routed_brains = out.routed_brains.clone();
                                }
                                let tok_offset = estimate_tokens(&accumulated_reasoning) as isize;
                                if let Some(inj) = handle_scan_outcome(
                                    state,
                                    &locira,
                                    &cfg,
                                    mounted_brains,
                                    &mut gate,
                                    &mut thalamus_turn,
                                    &mut wm,
                                    &mut item_brain_hints,
                                    &mut minds_eye_seen,
                                    &mut minds_eye_injections,
                                    &prompt_text,
                                    request_id,
                                    effective_model,
                                    &accumulated_reasoning,
                                    tok_offset,
                                    out,
                                    &mut intuitions_count,
                                ).await {
                                    if ends_at_safe_boundary(&accumulated_reasoning) {
                                        pending_injection_text = Some(inj);
                                        abort_segment = true;
                                        break 'stream_loop;
                                    } else {
                                        deferred_injection = Some(inj);
                                        deferred_chars_seen = 0;
                                    }
                                }
                            }
                        }
                    }
                    chunk_opt = byte_stream.next() => {
                        match chunk_opt {
                            None => {
                                if byte_buf.is_empty() {
                                    break 'stream_loop;
                                }
                                if !byte_buf.ends_with(b"\n") {
                                    byte_buf.push(b'\n');
                                }
                                stream_eof = true;
                            }
                            Some(chunk_res) => {
                                let bytes = chunk_res.map_err(|e| format!("Upstream stream read error: {e}"))?;
                                byte_buf.extend_from_slice(&bytes);
                            }
                        }

                        while let Some(nl_pos) = byte_buf.iter().position(|&b| b == b'\n') {
                            let line_bytes: Vec<u8> = byte_buf.drain(..=nl_pos).collect();
                            let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
                            if line.is_empty() || !line.starts_with("data:") {
                                continue;
                            }
                            let raw = line[5..].trim();
                            if raw == "[DONE]" {
                                if allow_interrupt && !saw_output_phase {
                                    if let Some(inj) = deferred_injection.take() {
                                        pending_injection_text = Some(inj);
                                        abort_segment = true;
                                        break 'stream_loop;
                                    }
                                    if let Some(task) = in_flight_scan.take() {
                                        if let Ok(out) = task.finish().await {
                                            update_sticky_brains(&mut sticky_brains, &out.cands);
                                            if !out.routed_brains.is_empty() {
                                                last_routed_brains = out.routed_brains.clone();
                                            }
                                            let tok_offset = estimate_tokens(&accumulated_reasoning) as isize;
                                            if let Some(inj) = handle_scan_outcome(
                                                state,
                                                &locira,
                                                &cfg,
                                                mounted_brains,
                                                &mut gate,
                                                &mut thalamus_turn,
                                                &mut wm,
                                                &mut item_brain_hints,
                                                &mut minds_eye_seen,
                                                &mut minds_eye_injections,
                                                &prompt_text,
                                                request_id,
                                                effective_model,
                                                &accumulated_reasoning,
                                                tok_offset,
                                                out,
                                                &mut intuitions_count,
                                            ).await {
                                                pending_injection_text = Some(inj);
                                                abort_segment = true;
                                                break 'stream_loop;
                                            }
                                        }
                                    }
                                }
                                break 'stream_loop;
                            }
                            let Ok(mut chunk) = serde_json::from_str::<Value>(raw) else {
                                continue;
                            };

                            let has_c0 = chunk
                                .get("choices")
                                .and_then(Value::as_array)
                                .and_then(|arr| arr.first())
                                .is_some();
                            if !has_c0 {
                                if !emit_downstream_chunk(tx, collector, chunk).await {
                                    return Ok(());
                                }
                                continue;
                            }

                            let delta = chunk["choices"][0]
                                .get("delta")
                                .cloned()
                                .unwrap_or_else(|| json!({}));
                            let mut reasoning_tok = delta
                                .get("reasoning_content")
                                .or_else(|| delta.get("reasoning"))
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let content_tok = delta
                                .get("content")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let has_tool_calls = delta
                                .get("tool_calls")
                                .and_then(Value::as_array)
                                .map(|a| !a.is_empty())
                                .unwrap_or(false);
                            let mut from_inline_think = false;

                            if !reasoning_tok.is_empty() {
                                assume_prefixed_think_content = false;
                            }

                            if has_tool_calls {
                                if assume_prefixed_think_content {
                                    assume_prefixed_think_content = false;
                                    if !prefixed_think_buf.is_empty() {
                                        let raw_tail = std::mem::take(&mut prefixed_think_buf);
                                        let (un_echoed, rem) = strip_echoed_prefix(
                                            &raw_tail,
                                            &remaining_echo_prefix,
                                        );
                                        remaining_echo_prefix = rem;
                                        let mut clean_tail =
                                            mimicry_reasoning_stripper.push(&un_echoed);
                                        clean_tail.push_str(&mimicry_reasoning_stripper.flush());
                                        if !clean_tail.is_empty() {
                                            segment_reasoning.push_str(&clean_tail);
                                            accumulated_reasoning.push_str(&clean_tail);
                                            let emit_tail =
                                                if cfg.cognitive.hide_injected_xml_downstream {
                                                    let mut t = downstream_reasoning_stripper
                                                        .push(&clean_tail);
                                                    t.push_str(
                                                        &downstream_reasoning_stripper.flush(),
                                                    );
                                                    t
                                                } else {
                                                    clean_tail
                                                };
                                            if !emit_tail.is_empty() {
                                                let tail_delta = if used_inline_think {
                                                    json!({ "content": emit_tail })
                                                } else {
                                                    json!({ "reasoning_content": emit_tail })
                                                };
                                                if !emit_downstream_chunk(
                                                    tx,
                                                    collector,
                                                    json!({
                                                        "id": format!("chatcmpl-{request_id}"),
                                                        "object": "chat.completion.chunk",
                                                        "created": now_unix_secs(),
                                                        "model": effective_model,
                                                        "choices": [{
                                                            "index": 0,
                                                            "delta": tail_delta,
                                                            "finish_reason": Value::Null
                                                        }]
                                                    }),
                                                )
                                                .await
                                                {
                                                    return Ok(());
                                                }
                                            }
                                        }
                                    }
                                }
                                in_reasoning = false;
                                saw_output_phase = true;
                            }

                            if !content_tok.is_empty() {
                                if reasoning_tok.is_empty() && in_reasoning && !saw_output_phase {
                                    if content_tok.contains("<think>") || content_tok.contains("[THINK]") || in_think_content {
                                        assume_prefixed_think_content = false;
                                        in_think_content = true;
                                        used_inline_think = true;
                                        from_inline_think = true;
                                        if content_tok.contains("<think>") || content_tok.contains("[THINK]") {
                                            pending_open_think_tag = true;
                                        }
                                        let close_hit = content_tok
                                            .split_once("</think>")
                                            .map(|(a, b)| (a, b, "</think>"))
                                            .or_else(|| content_tok.split_once("[/THINK]").map(|(a, b)| (a, b, "[/THINK]")));
                                        if let Some((pre, post, close_tag)) = close_hit {
                                            let pre_raw = pre.replace("<think>", "").replace("[THINK]", "");
                                            let (un_echoed, rem) = strip_echoed_prefix(
                                                &pre_raw,
                                                &remaining_echo_prefix,
                                            );
                                            remaining_echo_prefix = rem;
                                            let mut clean_pre =
                                                mimicry_reasoning_stripper.push(&un_echoed);
                                            clean_pre.push_str(&mimicry_reasoning_stripper.flush());
                                            if !clean_pre.is_empty() {
                                                segment_reasoning.push_str(&clean_pre);
                                                accumulated_reasoning.push_str(&clean_pre);
                                            }
                                            let open_prefix = if std::mem::take(&mut pending_open_think_tag) {
                                                if close_tag == "[/THINK]" { "[THINK]" } else { "<think>" }
                                            } else {
                                                ""
                                            };
                                            if let Some(d_mut) = chunk["choices"][0]
                                                .get_mut("delta")
                                                .and_then(Value::as_object_mut)
                                            {
                                                d_mut.insert(
                                                    "content".to_string(),
                                                    Value::String(format!(
                                                        "{open_prefix}{clean_pre}{close_tag}{post}"
                                                    )),
                                                );
                                            }
                                            in_think_content = false;
                                            in_reasoning = false;
                                            saw_output_phase = true;
                                        } else {
                                            reasoning_tok = content_tok.replace("<think>", "").replace("[THINK]", "");
                                        }
                                    } else if assume_prefixed_think_content {
                                        prefixed_think_buf.push_str(&content_tok);
                                        let has_finish = chunk["choices"][0]
                                            .get("finish_reason")
                                            .map(|f| !f.is_null())
                                            .unwrap_or(false);
                                        if let Some((start, end, close_tag)) =
                                            find_think_close_tag(&prefixed_think_buf)
                                        {
                                            let pre = prefixed_think_buf[..start].to_string();
                                            let post = prefixed_think_buf[end..].to_string();
                                            prefixed_think_buf.clear();
                                            let (un_echoed, rem) = strip_echoed_prefix(
                                                &pre,
                                                &remaining_echo_prefix,
                                            );
                                            remaining_echo_prefix = rem;
                                            let mut clean_pre =
                                                mimicry_reasoning_stripper.push(&un_echoed);
                                            clean_pre.push_str(&mimicry_reasoning_stripper.flush());
                                            if !clean_pre.is_empty() {
                                                segment_reasoning.push_str(&clean_pre);
                                                accumulated_reasoning.push_str(&clean_pre);
                                            }
                                            if used_inline_think {
                                                if let Some(d_mut) = chunk["choices"][0]
                                                    .get_mut("delta")
                                                    .and_then(Value::as_object_mut)
                                                {
                                                    d_mut.insert(
                                                        "content".to_string(),
                                                        Value::String(format!(
                                                            "{clean_pre}{close_tag}{post}"
                                                        )),
                                                    );
                                                }
                                            } else {
                                                if !clean_pre.is_empty() {
                                                    let emit_pre = if cfg
                                                        .cognitive
                                                        .hide_injected_xml_downstream
                                                    {
                                                        let mut t = downstream_reasoning_stripper
                                                            .push(&clean_pre);
                                                        t.push_str(
                                                            &downstream_reasoning_stripper.flush(),
                                                        );
                                                        t
                                                    } else {
                                                        clean_pre.clone()
                                                    };
                                                    if !emit_pre.is_empty() {
                                                        if !emit_downstream_chunk(
                                                            tx,
                                                            collector,
                                                            json!({
                                                                "id": format!("chatcmpl-{request_id}"),
                                                                "object": "chat.completion.chunk",
                                                                "created": now_unix_secs(),
                                                                "model": effective_model,
                                                                "choices": [{
                                                                    "index": 0,
                                                                    "delta": { "reasoning_content": emit_pre },
                                                                    "finish_reason": Value::Null
                                                                }]
                                                            }),
                                                        )
                                                        .await
                                                        {
                                                            return Ok(());
                                                        }
                                                    }
                                                }
                                                if let Some(d_mut) = chunk["choices"][0]
                                                    .get_mut("delta")
                                                    .and_then(Value::as_object_mut)
                                                {
                                                    if post.is_empty() {
                                                        d_mut.remove("content");
                                                    } else {
                                                        d_mut.insert(
                                                            "content".to_string(),
                                                            Value::String(post),
                                                        );
                                                    }
                                                }
                                            }
                                            if allow_interrupt
                                                && cfg.cognitive.enable_conscious_verbs
                                                && conscious_calls < cfg.gate.max_conscious_calls
                                                && verb_scan_pos <= segment_reasoning.len()
                                            {
                                                let unscanned = &segment_reasoning[verb_scan_pos..];
                                                let detected = if is_inner_voice {
                                                    find_latest_inline_verb(unscanned).map(
                                                        |(_s, _e, raw)| {
                                                            (
                                                                segment_reasoning.len(),
                                                                raw,
                                                            )
                                                        },
                                                    )
                                                } else {
                                                    brain_tag_complete_regex().find(unscanned).map(
                                                        |m| {
                                                            (
                                                                verb_scan_pos + m.end(),
                                                                m.as_str().to_string(),
                                                            )
                                                        },
                                                    )
                                                };
                                                if let Some((next_scan_pos, raw_verb)) = detected {
                                                    verb_scan_pos = next_scan_pos;
                                                    if let Some(verb) = parse_verb_tag(&raw_verb) {
                                                        if seen_verbs.insert(verb_dedup_key_with_brain(&verb, &item_brain_hints))
                                                        {
                                                            drop(in_flight_scan.take());
                                                            conscious_calls += 1;
                                                            let inj = execute_conscious_verb(
                                                                state,
                                                                &locira,
                                                                minds_eye_client.as_ref(),
                                                                &cfg,
                                                                mounted_brains,
                                                                &mut item_brain_hints,
                                                                &mut seen_verbs,
                                                                &sticky_brains,
                                                                &last_routed_brains,
                                                                &mut wm,
                                                                &mut gate,
                                                                request_id,
                                                                effective_model,
                                                                is_inner_voice,
                                                                &verb,
                                                            )
                                                            .await;
                                                            pending_injection_text = Some(inj);
                                                            abort_segment = true;
                                                            break 'stream_loop;
                                                        }
                                                    }
                                                }
                                            }
                                            assume_prefixed_think_content = false;
                                            in_think_content = false;
                                            in_reasoning = false;
                                            saw_output_phase = true;
                                        } else {
                                            let hold_len = if has_finish {
                                                0
                                            } else {
                                                partial_think_close_suffix_len(&prefixed_think_buf)
                                            };
                                            let emit_len =
                                                prefixed_think_buf.len().saturating_sub(hold_len);
                                            if emit_len == 0 && !has_finish {
                                                continue;
                                            }
                                            let emit_str: String =
                                                prefixed_think_buf.drain(..emit_len).collect();
                                            let clean_emit = emit_str
                                                .replace("<think>", "")
                                                .replace("[THINK]", "");
                                            if has_finish {
                                                assume_prefixed_think_content = false;
                                            }
                                            if clean_emit.is_empty() && !has_finish {
                                                continue;
                                            }
                                            reasoning_tok = clean_emit;
                                            if used_inline_think {
                                                from_inline_think = true;
                                            } else {
                                                from_inline_think = false;
                                                if let Some(d_mut) = chunk["choices"][0]
                                                    .get_mut("delta")
                                                    .and_then(Value::as_object_mut)
                                                {
                                                    d_mut.remove("content");
                                                    d_mut.insert(
                                                        "reasoning_content".to_string(),
                                                        Value::String(reasoning_tok.clone()),
                                                    );
                                                }
                                            }
                                        }
                                    } else if let Some((pre, post)) = content_tok.split_once("[/THINK]") {
                                        used_inline_think = true;
                                        let mut clean_pre = mimicry_reasoning_stripper.push(pre);
                                        clean_pre.push_str(&mimicry_reasoning_stripper.flush());
                                        if !clean_pre.is_empty() {
                                            segment_reasoning.push_str(&clean_pre);
                                            accumulated_reasoning.push_str(&clean_pre);
                                        }
                                        if let Some(d_mut) = chunk["choices"][0]
                                            .get_mut("delta")
                                            .and_then(Value::as_object_mut)
                                        {
                                            d_mut.insert(
                                                "content".to_string(),
                                                Value::String(format!("{clean_pre}[/THINK]{post}")),
                                            );
                                        }
                                        in_reasoning = false;
                                        saw_output_phase = true;
                                    } else {
                                        in_reasoning = false;
                                        saw_output_phase = true;
                                    }
                                } else {
                                    in_reasoning = false;
                                    saw_output_phase = true;
                                }
                            }

                            if saw_output_phase || !in_reasoning {
                                if allow_interrupt {
                                    if let Some(inj) = deferred_injection.take() {
                                        pending_injection_text = Some(inj);
                                        abort_segment = true;
                                        break 'stream_loop;
                                    }
                                    if let Some(task) = in_flight_scan.take() {
                                        if let Ok(out) = task.finish().await {
                                            update_sticky_brains(&mut sticky_brains, &out.cands);
                                            if !out.routed_brains.is_empty() {
                                                last_routed_brains = out.routed_brains.clone();
                                            }
                                            let tok_offset = estimate_tokens(&accumulated_reasoning) as isize;
                                            if let Some(inj) = handle_scan_outcome(
                                                state,
                                                &locira,
                                                &cfg,
                                                mounted_brains,
                                                &mut gate,
                                                &mut thalamus_turn,
                                                &mut wm,
                                                &mut item_brain_hints,
                                                &mut minds_eye_seen,
                                                &mut minds_eye_injections,
                                                &prompt_text,
                                                request_id,
                                                effective_model,
                                                &accumulated_reasoning,
                                                tok_offset,
                                                out,
                                                &mut intuitions_count,
                                            ).await {
                                                pending_injection_text = Some(inj);
                                                abort_segment = true;
                                                break 'stream_loop;
                                            }
                                        }
                                    }
                                }

                                let maybe_mimic_clean = filter_downstream_chunk(
                                    chunk,
                                    &mut mimicry_reasoning_stripper,
                                    &mut mimicry_content_stripper,
                                );
                                let maybe_out = maybe_mimic_clean.and_then(|c| {
                                    if cfg.cognitive.hide_injected_xml_downstream {
                                        filter_downstream_chunk(
                                            c,
                                            &mut downstream_reasoning_stripper,
                                            &mut downstream_content_stripper,
                                        )
                                    } else {
                                        Some(c)
                                    }
                                });
                                if let Some(out_chunk) = maybe_out {
                                    if !emit_downstream_chunk(tx, collector, out_chunk).await {
                                        return Ok(());
                                    }
                                }
                                continue;
                            }

                            if !reasoning_tok.is_empty() {
                                let mut out_chunk = if !remaining_echo_prefix.is_empty() {
                                    let (stripped, rem) =
                                        strip_echoed_prefix(&reasoning_tok, &remaining_echo_prefix);
                                    remaining_echo_prefix = rem;
                                    if stripped.is_empty() {
                                        continue;
                                    }
                                    reasoning_tok = stripped;
                                    chunk.clone()
                                } else {
                                    chunk
                                };

                                // Always strip model-hallucinated <intuition>/<mem>/<differential> blocks
                                // before recording reasoning, detecting verbs, or emitting downstream.
                                let clean_reasoning = mimicry_reasoning_stripper.push(&reasoning_tok);
                                let has_finish = out_chunk["choices"][0]
                                    .get("finish_reason")
                                    .map(|f| !f.is_null())
                                    .unwrap_or(false);
                                if let Some(d_out) = out_chunk["choices"][0]["delta"].as_object_mut() {
                                    if from_inline_think {
                                        let content_out = if !clean_reasoning.is_empty()
                                            && std::mem::take(&mut pending_open_think_tag)
                                        {
                                            format!("<think>{clean_reasoning}")
                                        } else {
                                            clean_reasoning.clone()
                                        };
                                        d_out.insert(
                                            "content".to_string(),
                                            Value::String(content_out),
                                        );
                                    } else {
                                        if d_out.contains_key("reasoning_content") {
                                            d_out.insert(
                                                "reasoning_content".to_string(),
                                                Value::String(clean_reasoning.clone()),
                                            );
                                        }
                                        if d_out.contains_key("reasoning") {
                                            d_out.insert(
                                                "reasoning".to_string(),
                                                Value::String(clean_reasoning.clone()),
                                            );
                                        }
                                    }
                                }

                                let downstream_ready = !clean_reasoning.is_empty()
                                    || has_tool_calls
                                    || has_finish;
                                if downstream_ready {
                                    let maybe_out = if cfg.cognitive.hide_injected_xml_downstream {
                                        filter_downstream_chunk(
                                            out_chunk,
                                            &mut downstream_reasoning_stripper,
                                            &mut downstream_content_stripper,
                                        )
                                    } else {
                                        Some(out_chunk)
                                    };
                                    if let Some(clean_chunk) = maybe_out {
                                        if !emit_downstream_chunk(tx, collector, clean_chunk).await {
                                            return Ok(());
                                        }
                                    }
                                }

                                if clean_reasoning.is_empty() {
                                    continue;
                                }

                                segment_reasoning.push_str(&clean_reasoning);
                                accumulated_reasoning.push_str(&clean_reasoning);

                                if allow_interrupt && deferred_injection.is_some() {
                                    deferred_chars_seen += clean_reasoning.chars().count();
                                    if ends_at_safe_boundary(&accumulated_reasoning)
                                        || deferred_chars_seen >= 64
                                    {
                                        pending_injection_text = deferred_injection.take();
                                        abort_segment = true;
                                        break 'stream_loop;
                                    }
                                }

                                if allow_interrupt
                                    && cfg.cognitive.enable_conscious_verbs
                                    && conscious_calls < cfg.gate.max_conscious_calls
                                    && verb_scan_pos <= segment_reasoning.len()
                                {
                                    let detected = if is_inner_voice {
                                        let unscanned = &segment_reasoning[verb_scan_pos..];
                                        find_latest_inline_verb(unscanned)
                                            .map(|(_s, _e, raw)| (segment_reasoning.len(), raw))
                                    } else {
                                        let unscanned = &segment_reasoning[verb_scan_pos..];
                                        brain_tag_complete_regex()
                                            .find(unscanned)
                                            .map(|m| (verb_scan_pos + m.end(), m.as_str().to_string()))
                                    };
                                    if let Some((next_scan_pos, raw_verb)) = detected {
                                        verb_scan_pos = next_scan_pos;
                                        if let Some(verb) = parse_verb_tag(&raw_verb) {
                                            if !seen_verbs.insert(verb_dedup_key_with_brain(&verb, &item_brain_hints)) {
                                                continue;
                                            }
                                            drop(in_flight_scan.take());
                                            conscious_calls += 1;
                                            let inj = execute_conscious_verb(
                                                state,
                                                &locira,
                                                minds_eye_client.as_ref(),
                                                &cfg,
                                                mounted_brains,
                                                &mut item_brain_hints,
                                                &mut seen_verbs,
                                                &sticky_brains,
                                                &last_routed_brains,
                                                &mut wm,
                                                &mut gate,
                                                request_id,
                                                effective_model,
                                                is_inner_voice,
                                                &verb,
                                            )
                                            .await;
                                            pending_injection_text = Some(inj);
                                            abort_segment = true;
                                            break 'stream_loop;
                                        }
                                    }
                                }

                                if allow_interrupt
                                    && cfg.cognitive.enable_subconscious
                                    && in_flight_scan.is_none()
                                    && deferred_injection.is_none()
                                {
                                    if let Some(clause) = monitor.push_chunk(&clean_reasoning) {
                                        let tok_offset =
                                            estimate_tokens(&accumulated_reasoning) as isize;
                                        if !is_boilerplate_clause(&clause)
                                            && gate.can_scan(tok_offset)
                                        {
                                            clause_index += 1;
                                            scans_count += 1;
                                            let q_t = monitor.build_grounded_query(&clause, &wm);
                                            let routing_ctx = format!("{anchor_seed} {clause}");
                                            let loc_clone = locira.clone();
                                            let brains_clone = mounted_brains.to_vec();
                                            let sticky_clone = sticky_brains.clone();
                                            let top_k = cfg.cognitive.subconscious_top_k;
                                            let c_idx = clause_index;
                                            let clause_clone = clause.clone();
                                            let me_clone = minds_eye_client.clone();
                                            let goal_clone = minds_eye_goal.clone();
                                            in_flight_scan = Some(ScanTask(tokio::spawn(async move {
                                                let scan_t0 = Instant::now();
                                                let loc_fut = loc_clone.recall_with_context(
                                                    &q_t,
                                                    &routing_ctx,
                                                    &brains_clone,
                                                    &sticky_clone,
                                                    None,
                                                    None,
                                                    top_k,
                                                );
                                                let me_fut = async {
                                                    match me_clone {
                                                        Some(me) => me.post_thought(&clause_clone, &goal_clone, c_idx).await,
                                                        None => None,
                                                    }
                                                };
                                                let (loc_res, minds_eye) = tokio::join!(loc_fut, me_fut);
                                                let (cands, routed_brains) = loc_res.unwrap_or_else(|_| (Vec::new(), Vec::new()));
                                                let lat_ms = scan_t0.elapsed().as_secs_f64() * 1000.0;
                                                ScanOutcome {
                                                    clause_index: c_idx,
                                                    clause: clause_clone,
                                                    cands,
                                                    routed_brains,
                                                    minds_eye,
                                                    lat_ms,
                                                }
                                            })));
                                        }
                                    }
                                }
                            }
                        }
                        if stream_eof {
                            break 'stream_loop;
                        }
                    }
                }
            }

            drop(in_flight_scan.take());

            if let Some(inj) = pending_injection_text.take() {
                accumulated_reasoning.push_str(&inj);
                monitor.reset();
                mimicry_reasoning_stripper.reset();
                mimicry_content_stripper.reset();
                if emit_injected_downstream {
                    let delta_inj = if used_inline_think {
                        let prefix = if std::mem::take(&mut pending_open_think_tag) {
                            "<think>"
                        } else {
                            ""
                        };
                        json!({ "content": format!("{prefix}{inj}") })
                    } else {
                        json!({ "reasoning_content": inj, "reasoning": inj })
                    };
                    let _ = emit_downstream_chunk(
                        tx,
                        collector,
                        json!({
                            "id": format!("chatcmpl-{request_id}"),
                            "object": "chat.completion.chunk",
                            "created": now_unix_secs(),
                            "model": effective_model,
                            "choices": [{
                                "index": 0,
                                "delta": delta_inj,
                                "finish_reason": Value::Null
                            }]
                        }),
                    )
                    .await;
                }
                break;
            }

            if !abort_segment {
                if assume_prefixed_think_content && !prefixed_think_buf.is_empty() {
                    let raw_tail = std::mem::take(&mut prefixed_think_buf);
                    let (un_echoed, rem) = strip_echoed_prefix(&raw_tail, &remaining_echo_prefix);
                    remaining_echo_prefix = rem;
                    let mut clean_tail = mimicry_reasoning_stripper.push(&un_echoed);
                    clean_tail.push_str(&mimicry_reasoning_stripper.flush());
                    if !clean_tail.is_empty() {
                        segment_reasoning.push_str(&clean_tail);
                        accumulated_reasoning.push_str(&clean_tail);
                        let emit_tail = if cfg.cognitive.hide_injected_xml_downstream {
                            let mut t = downstream_reasoning_stripper.push(&clean_tail);
                            t.push_str(&downstream_reasoning_stripper.flush());
                            t
                        } else {
                            clean_tail
                        };
                        if !emit_tail.is_empty() {
                            let tail_delta = if used_inline_think {
                                json!({ "content": emit_tail })
                            } else {
                                json!({ "reasoning_content": emit_tail })
                            };
                            let _ = emit_downstream_chunk(
                                tx,
                                collector,
                                json!({
                                    "id": format!("chatcmpl-{request_id}"),
                                    "object": "chat.completion.chunk",
                                    "created": now_unix_secs(),
                                    "model": effective_model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": tail_delta,
                                        "finish_reason": Value::Null
                                    }]
                                }),
                            )
                            .await;
                        }
                    }
                }
                let _ = (&mut remaining_echo_prefix, &mut segment_reasoning);
                let m_tail_r = mimicry_reasoning_stripper.flush();
                let m_tail_c = mimicry_content_stripper.flush();
                let (tail_r, tail_c) = if cfg.cognitive.hide_injected_xml_downstream {
                    let mut r = downstream_reasoning_stripper.push(&m_tail_r);
                    r.push_str(&downstream_reasoning_stripper.flush());
                    let mut c = downstream_content_stripper.push(&m_tail_c);
                    c.push_str(&downstream_content_stripper.flush());
                    (r, c)
                } else {
                    (m_tail_r, m_tail_c)
                };
                if !tail_r.is_empty() || !tail_c.is_empty() {
                    let mut delta_obj = serde_json::Map::new();
                    if used_inline_think {
                        let merged = format!("{tail_r}{tail_c}");
                        if !merged.is_empty() {
                            delta_obj.insert("content".to_string(), Value::String(merged));
                        }
                    } else {
                        if !tail_r.is_empty() {
                            delta_obj
                                .insert("reasoning_content".to_string(), Value::String(tail_r));
                        }
                        if !tail_c.is_empty() {
                            delta_obj.insert("content".to_string(), Value::String(tail_c));
                        }
                    }
                    if !delta_obj.is_empty() {
                        let _ = emit_downstream_chunk(
                            tx,
                            collector,
                            json!({
                                "id": format!("chatcmpl-{request_id}"),
                                "object": "chat.completion.chunk",
                                "created": now_unix_secs(),
                                "model": effective_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": Value::Object(delta_obj),
                                    "finish_reason": Value::Null
                                }]
                            }),
                        )
                        .await;
                    }
                }
                let elapsed = (t_start.elapsed().as_secs_f64() * 1000.0).round();
                state
                    .emit_activity(ActivityEvent::now(
                        "request_done",
                        request_id,
                        effective_model,
                        format!(
                            "Completed in {elapsed} ms ({scans_count} scans, {intuitions_count} intuitions, {conscious_calls} verbs)"
                        ),
                        json!({
                            "wall_clock_ms": elapsed,
                            "scans": scans_count,
                            "intuitions": intuitions_count,
                            "verbs": conscious_calls,
                            "cognitive": true,
                        }),
                    ))
                    .await;
                return Ok(());
            }
        }
    }

    Ok(())
}

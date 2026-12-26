use axum::body::{Body, Bytes};
use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use callosa::api::build_router;
use callosa::cognitive::gate::MetacognitiveGate;
use callosa::cognitive::models::{Candidate, MemoryItem, WorkingMemory};
use callosa::cognitive::monitor::StreamXmlStripper;
use callosa::config::{AppConfig, GateConfig};
use callosa::discovery::{DiscoveredLocira, DiscoveredServer, DiscoveryResult, LociraBrain};
use callosa::state::AppState;
use futures::stream;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

fn sse_bytes_stream_response(chunks: Vec<Vec<u8>>, chunk_delay_ms: u64) -> Response {
    let s = stream::unfold((chunks.into_iter(), chunk_delay_ms), |(mut it, delay)| async move {
        let next = it.next()?;
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        Some((Ok::<Bytes, Infallible>(Bytes::from(next)), (it, delay)))
    });
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        )],
        Body::from_stream(s),
    )
        .into_response()
}

fn byte_slices(s: &str, size: usize) -> Vec<Vec<u8>> {
    s.as_bytes().chunks(size).map(|c| c.to_vec()).collect()
}

async fn start_proxy_with_routers(
    upstream_router: Router,
    locira_router: Option<Router>,
    cfg_mutator: impl FnOnce(&mut AppConfig),
) -> (u16, AppState, std::path::PathBuf) {
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, upstream_router).await;
    });

    let (locira_info, locira_brains) = if let Some(l_app) = locira_router {
        let l_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let l_port = l_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(l_listener, l_app).await;
        });
        (
            Some(DiscoveredLocira {
                url: format!("http://127.0.0.1:{l_port}"),
                latency_ms: 1.0,
                brain_count: 1,
                total_items: 1,
                default_brain: "core".into(),
                is_local: true,
            }),
            vec![LociraBrain {
                id: "core".into(),
                name: "Core".into(),
                description: "".into(),
                is_default: true,
                item_count: 1,
                domain: "".into(),
            }],
        )
    } else {
        (None, Vec::new())
    };

    let tmp_cfg = std::env::temp_dir().join(format!("callosa_adv_{}.json", uuid::Uuid::new_v4()));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.selection.default_model = Some("adv-model".into());
    if locira_info.is_some() {
        cfg.selection.mounted_brains = vec!["core".into()];
    }
    cfg_mutator(&mut cfg);

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Adversarial Mock LLM".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM".into(),
        latency_ms: 1.0,
        models: vec!["adv-model".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("adv-model".into(), srv.clone());

    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: locira_info,
            locira_brains,
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    {
        let mut ab = state.inner.active_bind.write().await;
        *ab = ("127.0.0.1".into(), proxy_port);
    }
    {
        let mut cfg_w = state.inner.config.write().await;
        cfg_w.server.port = proxy_port;
    }
    let router = build_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    (proxy_port, state, tmp_cfg)
}

#[tokio::test]
async fn large_payload_over_2mb_does_not_413() {
    let seen_len = Arc::new(AtomicUsize::new(0));
    let sl = seen_len.clone();
    let upstream = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let sl = sl.clone();
                async move {
                    let s = serde_json::to_string(&body).unwrap_or_default();
                    sl.store(s.len(), Ordering::SeqCst);
                    let sse = format!(
                        "data: {}\n\ndata: [DONE]\n\n",
                        json!({"id":"big1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"big ok"},"finish_reason":"stop"}]})
                    );
                    sse_bytes_stream_response(vec![sse.into_bytes()], 0)
                }
            }),
        )
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024));

    let locira = Router::new().route(
        "/v1/recall",
        post(|| async {
            Json(json!({"brief_id":"b","warnings":[],"playbooks_and_rules":[],"memories":[],"beliefs":[]}))
        }),
    );

    let (proxy_port, _state, tmp_cfg) =
        start_proxy_with_routers(upstream, Some(locira), |_| {}).await;
    let client = reqwest::Client::new();
    let big_blob = "A".repeat(2_600_000);
    let resp = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": false,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Inspect this image" },
                        { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{big_blob}") } }
                    ]
                }
            ]
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let val: Value = resp.json().await.unwrap();
    assert_eq!(val["choices"][0]["message"]["content"], "big ok");
    assert!(seen_len.load(Ordering::SeqCst) > 2_500_000);
    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn utf8_multibyte_split_across_chunks_survives_passthrough_and_cognitive() {
    let text = "café — 🚀 日本語 тест";
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            let line1 = format!(
                "data: {}\n\n",
                json!({"id":"u1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"reasoning_content":text},"finish_reason":null}]})
            );
            let line2 = format!(
                "data: {}\n\n",
                json!({"id":"u1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":text},"finish_reason":"stop"}]})
            );
            let full = format!("{line1}{line2}data: [DONE]\n\n");
            // 1 byte per chunk splits multi-byte UTF-8 sequences!
            sse_bytes_stream_response(byte_slices(&full, 1), 0)
        }),
    );

    let locira = Router::new().route(
        "/v1/recall",
        post(|| async {
            Json(json!({"brief_id":"b","warnings":[],"playbooks_and_rules":[],"memories":[],"beliefs":[]}))
        }),
    );

    let (proxy_port, _state, tmp_cfg) =
        start_proxy_with_routers(upstream, Some(locira), |_| {}).await;
    let client = reqwest::Client::new();

    // 1) Cognitive SSE stream
    let cog_body = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": true,
            "messages": [{ "role": "user", "content": "utf8 check" }]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!cog_body.contains('\u{FFFD}'), "cognitive leaked FFFD: {cog_body}");
    assert!(cog_body.contains(text));

    // 2) Passthrough SSE stream (1-byte chunks at UTF-8 boundaries!)
    client
        .post(format!("http://127.0.0.1:{proxy_port}/api/toggle"))
        .json(&json!({ "enabled": false }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let pt_bytes = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": true,
            "messages": [{ "role": "user", "content": "utf8 passthrough" }]
        }))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let pt_str = String::from_utf8(pt_bytes.to_vec()).expect("valid UTF-8 passthrough stream");
    assert!(!pt_str.contains('\u{FFFD}'));
    assert!(pt_str.contains(text));

    let _ = std::fs::remove_file(tmp_cfg);
}

#[test]
fn xml_stripper_torture_self_closing_nested_orphan_and_one_byte_chunks() {
    let run_char_by_char = |strip_brain: bool, input: &str| -> String {
        let mut s = if strip_brain {
            StreamXmlStripper::new()
        } else {
            StreamXmlStripper::mimicry_only()
        };
        let mut out = String::new();
        for ch in input.chars() {
            let mut buf = [0u8; 4];
            let slice = ch.encode_utf8(&mut buf);
            out.push_str(&s.push(slice));
        }
        out.push_str(&s.flush());
        out
    };

    // Self-closing <intuition/> must not swallow trailing text
    assert_eq!(
        run_char_by_char(true, "A <intuition id=\"1\" /> B <mem op=\"recall\" status=\"empty\" /> C"),
        "A  B  C"
    );

    // Nested <intuition> must track depth cleanly
    assert_eq!(
        run_char_by_char(
            true,
            "Start <intuition id=\"1\">outer <intuition id=\"2\">inner</intuition> still hidden</intuition> END"
        ),
        "Start  END"
    );

    // Stray orphan closing tags + mixed case
    assert_eq!(
        run_char_by_char(true, "Keep</intuition> me</MEM> </differential><INTUITION>x</intuition>!"),
        "Keep me !"
    );

    // 20 consecutive hallucinated <intuition> tags leave only real reasoning
    let spam = "<intuition id=\"1\">fake</intuition>".repeat(20);
    let combined = format!("Before {spam} After");
    assert_eq!(run_char_by_char(true, &combined), "Before  After");

    // Unclosed <intuition at EOF does not leak
    assert_eq!(run_char_by_char(false, "Good<intuition>never closed"), "Good");

    // mimicry_only preserves 1-char-split <brain .../> and strips mimicry
    assert_eq!(
        run_char_by_char(
            false,
            "Thought. </intuition> <intuition id=\"7\">halluc</intuition>Real <brain op=\"walk\" id=\"9\" />"
        ),
        "Thought.  Real <brain op=\"walk\" id=\"9\" />"
    );
}

#[tokio::test]
async fn dual_reasoning_keys_and_inline_think_mimicry_stripped() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let prompt = body["messages"]
                .as_array()
                .and_then(|a| a.last())
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let chunks = if prompt.contains("inline_think") {
                vec![
                    json!({"id":"it1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"<think>Analyzing "},"finish_reason":null}]}),
                    json!({"id":"it1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"<intuition id=\"9\">hallucinated</intuition>"},"finish_reason":null}]}),
                    json!({"id":"it1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":" real thought</think>Final answer"},"finish_reason":"stop"}]}),
                ]
            } else {
                vec![
                    json!({"id":"d1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"reasoning_content":"Clean <intuition>fake</intuition> mind","reasoning":"Clean <intuition>fake</intuition> mind"},"finish_reason":null}]}),
                    json!({"id":"d1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"Ok"},"finish_reason":"stop"}]}),
                ]
            };
            let mut payload = String::new();
            for c in chunks {
                payload.push_str(&format!("data: {c}\n\n"));
            }
            payload.push_str("data: [DONE]\n\n");
            sse_bytes_stream_response(vec![payload.into_bytes()], 0)
        }),
    );

    let locira = Router::new().route(
        "/v1/recall",
        post(|| async {
            Json(json!({"brief_id":"b","warnings":[],"playbooks_and_rules":[],"memories":[],"beliefs":[]}))
        }),
    );

    let (proxy_port, _state, tmp_cfg) =
        start_proxy_with_routers(upstream, Some(locira), |c| c.cognitive.hide_injected_xml_downstream = true).await;
    let client = reqwest::Client::new();

    // Dual reasoning + reasoning_content keys
    let dual_sse = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": true,
            "messages": [{ "role": "user", "content": "dual_keys" }]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!dual_sse.contains("fake"), "reasoning key leaked mimicry: {dual_sse}");
    assert!(dual_sse.contains("Clean  mind"));

    // Inline <think>...</think> mimicry in delta.content
    let inline_resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": false,
            "messages": [{ "role": "user", "content": "inline_think" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content = inline_resp["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!content.contains("hallucinated"), "inline think leaked mimicry: {content}");
    assert!(content.contains("<think>Analyzing"));
    assert!(content.contains("real thought</think>Final answer"));

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn non_stream_collector_preserves_usage_and_blocks_oom_tool_index() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let chunks = vec![
                json!({"id":"ns1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"tool_calls":[{"index":999999999,"id":"evil","type":"function","function":{"name":"bad","arguments":"{}"}},{"index":0,"id":"call_ok","type":"function","function":{"name":"good_fn","arguments":"{\"x\":1}"}}]},"finish_reason":"tool_calls"}]}),
                json!({"id":"ns1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}),
            ];
            let mut payload = String::new();
            for c in chunks {
                payload.push_str(&format!("data: {c}\n\n"));
            }
            payload.push_str("data: [DONE]\n\n");
            sse_bytes_stream_response(vec![payload.into_bytes()], 0)
        }),
    );

    let locira = Router::new().route(
        "/v1/recall",
        post(|| async {
            Json(json!({"brief_id":"b","warnings":[],"playbooks_and_rules":[],"memories":[],"beliefs":[]}))
        }),
    );

    let (proxy_port, _state, tmp_cfg) =
        start_proxy_with_routers(upstream, Some(locira), |_| {}).await;
    let client = reqwest::Client::new();

    // Edge inputs: null content and empty messages
    let r_ok: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": false,
            "messages": []
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_ok["usage"]["total_tokens"], 20);
    assert_eq!(r_ok["choices"][0]["message"]["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(r_ok["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "good_fn");

    let r_null: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "adv-model",
            "stream": false,
            "messages": [{ "role": "user", "content": Value::Null }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_null["choices"][0]["finish_reason"], "tool_calls");

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn upstream_and_locira_chaos_failures_graceful() {
    let mode = Arc::new(AtomicUsize::new(0));
    let m_up = mode.clone();

    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let m = m_up.load(Ordering::SeqCst);
            async move {
                match m {
                    0 => (StatusCode::TOO_MANY_REQUESTS, Json(json!({"error":"rate limited"}))).into_response(),
                    1 => {
                        // Garbage SSE + missing trailing newline on final data line
                        let raw = format!(
                            "data: not-json\n\ndata: {}",
                            json!({"id":"eof1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"eof tail"},"finish_reason":"stop"}]})
                        );
                        sse_bytes_stream_response(vec![raw.into_bytes()], 0)
                    }
                    2 => {
                        // Long reasoning triggering Locira scan, followed by delayed content
                        let c1 = format!(
                            "data: {}\n\n",
                            json!({"id":"ab1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"reasoning_content":"Inspecting complex database schema migration steps carefully across all worker shards now."},"finish_reason":null}]})
                        );
                        let c2 = format!(
                            "data: {}\n\n",
                            json!({"id":"ab1","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"final ok"},"finish_reason":"stop"}]})
                        );
                        sse_bytes_stream_response(vec![c1.into_bytes(), c2.into_bytes(), b"data: [DONE]\n\n".to_vec()], 40)
                    }
                    _ => {
                        // Keep upstream stream open long enough to test client-disconnect abort cleanly
                        let c1 = format!(
                            "data: {}\n\n",
                            json!({"id":"ab2","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"reasoning_content":"Inspecting complex database schema migration steps carefully across all worker shards now."},"finish_reason":null}]})
                        );
                        let c2 = format!(
                            "data: {}\n\n",
                            json!({"id":"ab2","object":"chat.completion.chunk","created":1,"model":"adv-model","choices":[{"index":0,"delta":{"content":"final ok"},"finish_reason":"stop"}]})
                        );
                        sse_bytes_stream_response(vec![c1.into_bytes(), c2.into_bytes(), b"data: [DONE]\n\n".to_vec()], 2000)
                    }
                }
            }
        }),
    );

    let locira_fail_mode = Arc::new(AtomicUsize::new(0));
    let lfm = locira_fail_mode.clone();
    let scan_aborted = Arc::new(AtomicBool::new(false));
    let sa = scan_aborted.clone();
    let scan_started = Arc::new(tokio::sync::Notify::new());
    let ss = scan_started.clone();

    struct AbortGuard(Arc<AtomicBool>, Arc<AtomicBool>);
    impl Drop for AbortGuard {
        fn drop(&mut self) {
            if !self.1.load(Ordering::SeqCst) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
    }

    let locira = Router::new().route(
        "/v1/recall",
        post(move || {
            let fm = lfm.load(Ordering::SeqCst);
            let sa = sa.clone();
            let ss = ss.clone();
            async move {
                if fm == 0 {
                    (StatusCode::INTERNAL_SERVER_ERROR, "broken locira").into_response()
                } else {
                    let completed = Arc::new(AtomicBool::new(false));
                    let _guard = AbortGuard(sa, completed.clone());
                    ss.notify_one();
                    tokio::time::sleep(Duration::from_millis(2500)).await;
                    completed.store(true, Ordering::SeqCst);
                    Json(json!({"brief_id":"slow","warnings":[],"playbooks_and_rules":[],"memories":[],"beliefs":[]})).into_response()
                }
            }
        }),
    );

    let (proxy_port, _state, tmp_cfg) =
        start_proxy_with_routers(upstream, Some(locira), |c| {
            c.monitor.min_clause_tokens = 6;
            c.gate.cooldown_tokens = 0;
        })
        .await;
    let client = reqwest::Client::new();

    // 1) Upstream 429 propagates cleanly without hanging
    let r429 = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({ "model": "adv-model", "stream": false, "messages": [{"role":"user","content":"hi"}] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r429.status(), StatusCode::BAD_GATEWAY);

    // 2) Garbage SSE + missing trailing \n still delivers final chunk
    mode.store(1, Ordering::SeqCst);
    let r_eof: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({ "model": "adv-model", "stream": false, "messages": [{"role":"user","content":"hi"}] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_eof["choices"][0]["message"]["content"], "eof tail");

    // 3) Failing Locira (HTTP 500) + multi-clause stream does not crash proxy
    mode.store(2, Ordering::SeqCst);
    let r_l500: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({ "model": "adv-model", "stream": false, "messages": [{"role":"user","content":"hi"}] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_l500["choices"][0]["message"]["content"], "final ok");

    // 4) Client disconnect aborts in-flight slow Locira scan
    mode.store(3, Ordering::SeqCst);
    locira_fail_mode.store(1, Ordering::SeqCst);
    let resp = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({ "model": "adv-model", "stream": true, "messages": [{"role":"user","content":"hi"}] }))
        .send()
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), scan_started.notified())
        .await
        .expect("expected in-flight Locira scan to start before client disconnect");
    drop(resp);
    let deadline = std::time::Instant::now() + Duration::from_millis(1500);
    while !scan_aborted.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(scan_aborted.load(Ordering::SeqCst), "expected in-flight scan to abort when client disconnected");

    let _ = std::fs::remove_file(tmp_cfg);
}

#[test]
fn cross_brain_same_id_does_not_dedup_collide() {
    let mut cfg = GateConfig::default();
    cfg.cooldown_tokens = 0;
    let mut gate = MetacognitiveGate::new(cfg);
    let wm = WorkingMemory::from_prompt("Audit database and cache rules", &["core".into(), "ops".into()]);

    gate.mark_delivered("core", 42, "Core deployment rule");

    // Different brain ("ops") with same numeric id=42 and distinct title must NOT collide!
    let ops_item = MemoryItem {
        id: 42,
        brain: "ops".into(),
        region: "amygdala".into(),
        title: "Never flush primary redis during peak traffic".into(),
        content: "Use rolling key expiration instead.".into(),
        trust_score: 0.98,
        stage: "graduated".into(),
        supersedes_id: None,
        valid_from: None,
        valid_until: None,
        anchor_changed: false,
        tags: vec![],
    };
    let dec = gate.evaluate(&[Candidate::new(ops_item, 0.92)], &wm, 50, 5.0);
    assert!(dec.fire, "same id in distinct brain should not be suppressed: {}", dec.reason);

    // Unknown brain "" dedups by id across any brain
    gate.mark_delivered("", 777, "");
    let any_brain_777 = MemoryItem {
        id: 777,
        brain: "billing".into(),
        region: "amygdala".into(),
        title: "Rate limit backoff alert".into(),
        content: "Apply exponential jitter.".into(),
        trust_score: 0.99,
        stage: "graduated".into(),
        supersedes_id: None,
        valid_from: None,
        valid_until: None,
        anchor_changed: false,
        tags: vec![],
    };
    let dec_unknown = gate.evaluate(&[Candidate::new(any_brain_777, 0.95)], &wm, 100, 5.0);
    assert!(!dec_unknown.fire);
    assert_eq!(dec_unknown.reason, "dedup");
}

#[tokio::test]
async fn concurrent_settings_and_brains_hammer_no_500_and_config_sanitized() {
    let upstream = Router::new().route("/v1/models", get(|| async { Json(json!({"data": []})) }));
    let (proxy_port, _state, tmp_cfg) =
        start_proxy_with_routers(upstream, None, |_| {}).await;
    let client = reqwest::Client::new();

    // Invalid port -> 400
    let mut bad_cfg = AppConfig::default();
    bad_cfg.server.host = "127.0.0.1".into();
    bad_cfg.server.port = 0;
    let r_bad = client
        .put(format!("http://127.0.0.1:{proxy_port}/api/settings"))
        .json(&bad_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);

    // Normalize 500 scan_ports (including 0) and negative thresholds/priorities
    let mut wild_cfg = client
        .get(format!("http://127.0.0.1:{proxy_port}/api/settings"))
        .send()
        .await
        .unwrap()
        .json::<AppConfig>()
        .await
        .unwrap();
    wild_cfg.network.scan_ports = (0u16..500).collect();
    wild_cfg.gate.thresholds.insert("tau_amyg".into(), -5.0);
    wild_cfg.gate.region_priority.insert("amygdala".into(), 99.0);
    let r_norm = client
        .put(format!("http://127.0.0.1:{proxy_port}/api/settings"))
        .json(&wild_cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(r_norm.status(), StatusCode::OK);
    let updated: AppConfig = client
        .get(format!("http://127.0.0.1:{proxy_port}/api/settings"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(updated.network.scan_ports.len(), 64);
    assert!(!updated.network.scan_ports.contains(&0));
    assert!((updated.gate.thresholds["tau_amyg"] - 0.05).abs() < 1e-9);
    assert!((updated.gate.region_priority["amygdala"] - 5.0).abs() < 1e-9);

    // 20-way concurrent hammering on settings/brains/toggle/preset -> zero 500s
    let mut handles = Vec::new();
    for i in 0..20 {
        let c = client.clone();
        let base_cfg = updated.clone();
        handles.push(tokio::spawn(async move {
            match i % 4 {
                0 => {
                    c.post(format!("http://127.0.0.1:{proxy_port}/api/brains"))
                        .json(&json!({ "brains": ["core", "core", "ops"] }))
                        .send()
                        .await
                        .unwrap()
                        .status()
                }
                1 => {
                    c.post(format!("http://127.0.0.1:{proxy_port}/api/toggle"))
                        .json(&json!({ "enabled": i % 2 == 0 }))
                        .send()
                        .await
                        .unwrap()
                        .status()
                }
                2 => {
                    c.post(format!("http://127.0.0.1:{proxy_port}/api/preset"))
                        .json(&json!({ "preset": if i % 8 == 2 { "active" } else { "balanced" } }))
                        .send()
                        .await
                        .unwrap()
                        .status()
                }
                _ => {
                    let mut cfg = base_cfg;
                    cfg.gate.cooldown_tokens = 30 + i * 2;
                    c.put(format!("http://127.0.0.1:{proxy_port}/api/settings"))
                        .json(&cfg)
                        .send()
                        .await
                        .unwrap()
                        .status()
                }
            }
        }));
    }

    for h in handles {
        let st = h.await.unwrap();
        assert_eq!(st, StatusCode::OK);
    }

    // Deduplicated mounted brains and valid on-disk JSON
    let _ = client
        .post(format!("http://127.0.0.1:{proxy_port}/api/brains"))
        .json(&json!({ "brains": ["core", "core", "ops", "core"] }))
        .send()
        .await
        .unwrap();
    let disk_raw = std::fs::read_to_string(&tmp_cfg).expect("state file readable");
    let disk_cfg: AppConfig = serde_json::from_str(&disk_raw).expect("valid state JSON");
    assert_eq!(disk_cfg.selection.mounted_brains, vec!["core", "ops"]);

    let _ = std::fs::remove_file(tmp_cfg);
}

#[test]
fn legacy_callosa_next_config_migrates_to_callosa_path() {
    let dir = std::env::temp_dir().join(format!("callosa_migr_{}", uuid::Uuid::new_v4()));
    let legacy_path = dir.join("callosa-next").join("state.json");
    let new_path = dir.join("callosa").join("state.json");

    let mut legacy_cfg = AppConfig::default();
    legacy_cfg.selection.mounted_brains = vec!["ops".into(), "core".into()];
    legacy_cfg.gate.cooldown_tokens = 72;
    legacy_cfg.save_atomic(&legacy_path).unwrap();
    assert!(!new_path.exists());

    let loaded = AppConfig::load_or_migrate(&new_path, Some(&legacy_path));
    assert_eq!(loaded.selection.mounted_brains, vec!["ops", "core"]);
    assert_eq!(loaded.gate.cooldown_tokens, 72);
    assert!(new_path.exists(), "migrated state.json should be persisted to new path");

    let _ = std::fs::remove_dir_all(dir);
}

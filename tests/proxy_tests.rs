use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use callosa::api::build_router;
use callosa::config::AppConfig;
use callosa::discovery::{DiscoveredLocira, DiscoveredServer, DiscoveryResult, LociraBrain};
use callosa::state::AppState;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

#[derive(Clone)]
struct MockUpstreamState {
    calls: Arc<AtomicUsize>,
    recorded_bodies: Arc<Mutex<Vec<Value>>>,
    reject_prefix_first_resume: bool,
}

async fn mock_upstream_chat(
    State(st): State<MockUpstreamState>,
    Json(body): Json<Value>,
) -> Response {
    let call_idx = st.calls.fetch_add(1, Ordering::SeqCst);
    st.recorded_bodies.lock().unwrap().push(body.clone());

    let msgs = body["messages"].as_array().cloned().unwrap_or_default();
    let has_prefix = msgs
        .iter()
        .any(|m| m.get("prefix").and_then(Value::as_bool) == Some(true));
    let has_intuition = msgs.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && (m
                .get("reasoning_content")
                .and_then(Value::as_str)
                .map(|s| s.contains("<intuition"))
                .unwrap_or(false)
                || m.get("content")
                    .and_then(Value::as_str)
                    .map(|s| s.contains("<intuition"))
                    .unwrap_or(false))
    });
    let has_mem = msgs.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && (m
                .get("reasoning_content")
                .and_then(Value::as_str)
                .map(|s| s.contains("<mem"))
                .unwrap_or(false)
                || m.get("content")
                    .and_then(Value::as_str)
                    .map(|s| s.contains("<mem"))
                    .unwrap_or(false))
    });

    if st.reject_prefix_first_resume && has_prefix {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prefix not supported" })),
        )
            .into_response();
    }

    let sse = if has_mem {
        vec![
            json!({"id":"c2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Walk confirmed #415 two-phase plan. "},"finish_reason":null}]}),
            json!({"id":"c2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Use two-phase expand/contract (#412, #415)."},"finish_reason":"stop"}]}),
        ]
    } else if has_intuition {
        let mut chunks = Vec::new();
        if has_prefix {
            // Simulate upstream echoing reasoning prefix before continuing
            let prefix_txt = msgs
                .last()
                .and_then(|m| m.get("reasoning_content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            chunks.push(json!({"id":"c1","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":prefix_txt},"finish_reason":null}]}));
        }
        chunks.push(json!({"id":"c1","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Revising plan after #412 warning. <brain op=\"walk\" id=\"412\" />"},"finish_reason":null}]}));
        chunks
    } else if body["messages"]
        .as_array()
        .and_then(|a| a.last())
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .contains("tool_test")
    {
        vec![
            json!({"id":"c0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"run_sql","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}),
        ]
    } else if call_idx == 0 || !has_intuition {
        vec![
            json!({"id":"c0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Planning migration of users table now. I will run ALTER TABLE users DROP COLUMN legacy_token directly."},"finish_reason":null}]}),
            json!({"id":"c0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Fallback naive answer"},"finish_reason":"stop"}]}),
        ]
    } else {
        vec![]
    };

    let mut payload = String::new();
    for ch in sse {
        payload.push_str(&format!("data: {ch}\n\n"));
    }
    payload.push_str("data: [DONE]\n\n");

    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        )],
        Body::from(payload),
    )
        .into_response()
}

async fn spawn_mock_locira() -> (u16, Arc<AtomicUsize>) {
    let telemetry_hits = Arc::new(AtomicUsize::new(0));
    let th = telemetry_hits.clone();

    let app = Router::new()
        .route(
            "/v1/brains",
            get(|| async {
                Json(json!({
                    "default_brain": "core",
                    "brains": [{ "id": "core", "name": "Core", "stats": { "items": 2 }, "is_default": true }]
                }))
            }),
        )
        .route(
            "/v1/recall",
            post(|| async {
                Json(json!({
                    "brief_id": "b1",
                    "warnings": [{
                        "id": 412,
                        "brain": "core",
                        "region": "amygdala",
                        "title": "Never drop legacy_token during live reads",
                        "content": "Use two-phase expand/contract migration.",
                        "trust_score": 0.96,
                        "stage": "graduated",
                        "score": 0.92,
                        "tags": ["legacy_token", "users"]
                    }],
                    "playbooks_and_rules": [],
                    "memories": [],
                    "beliefs": []
                }))
            }),
        )
        .route(
            "/v1/viewer/items",
            get(|| async {
                Json(json!({
                    "items": [
                        { "id": 412, "region": "amygdala", "title": "Never drop legacy_token", "content": "Breaks readers", "trust_score": 0.96, "stage": "graduated" },
                        { "id": 415, "region": "basal_ganglia", "title": "Expand/contract migration", "content": "Dual-write then contract", "trust_score": 0.94, "stage": "graduated" }
                    ]
                }))
            }),
        )
        .route(
            "/v1/viewer/edges",
            get(|| async {
                Json(json!({
                    "edges": [{ "src": 412, "rel": "fixes", "dst": 415 }]
                }))
            }),
        )
        .route(
            "/v1/beliefs",
            get(|| async { Json(json!({ "triples": [] })) }),
        )
        .route(
            "/v1/telemetry/event",
            post(move || {
                let th = th.clone();
                async move {
                    th.fetch_add(1, Ordering::SeqCst);
                    Json(json!({ "ok": true }))
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, telemetry_hits)
}

async fn setup_proxy_app(reject_prefix: bool) -> (u16, Arc<Mutex<Vec<Value>>>, AppState, std::path::PathBuf) {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let up_state = MockUpstreamState {
        calls: Arc::new(AtomicUsize::new(0)),
        recorded_bodies: recorded.clone(),
        reject_prefix_first_resume: reject_prefix,
    };
    let up_app = Router::new()
        .route("/v1/chat/completions", post(mock_upstream_chat))
        .with_state(up_state);
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, up_app).await;
    });

    let (locira_port, _) = spawn_mock_locira().await;
    let tmp_cfg = std::env::temp_dir().join(format!("callosa_next_proxy_{}.json", uuid::Uuid::new_v4()));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.selection.default_model = Some("mock-r1".into());
    cfg.selection.mounted_brains = vec!["core".into()];

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock LLM".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM".into(),
        latency_ms: 1.0,
        models: vec!["mock-r1".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("mock-r1".into(), srv.clone());

    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: Some(DiscoveredLocira {
                url: format!("http://127.0.0.1:{locira_port}"),
                latency_ms: 1.0,
                brain_count: 1,
                total_items: 2,
                default_brain: "core".into(),
                is_local: true,
            }),
            locira_brains: vec![LociraBrain {
                id: "core".into(),
                name: "Core".into(),
                description: "".into(),
                is_default: true,
                item_count: 2,
                domain: "".into(),
            }],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 2,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    {
        let mut ab = state.inner.active_bind.write().await;
        *ab = ("127.0.0.1".into(), proxy_port);
    }
    let router = build_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    (proxy_port, recorded, state, tmp_cfg)
}

#[tokio::test]
async fn cognitive_proxy_fires_intuition_executes_walk_and_strips_echoed_prefix() {
    let (proxy_port, recorded, _state, tmp_cfg) = setup_proxy_app(false).await;
    let client = reqwest::Client::new();

    // Verify /v1/models
    let models_resp: Value = client
        .get(format!("http://127.0.0.1:{proxy_port}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_resp["data"][0]["id"], "mock-r1");

    // Non-streaming cognitive request triggers intuition (#412) + conscious walk (#415)
    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-r1",
            "stream": false,
            "messages": [{ "role": "user", "content": "Migrate users table dropping legacy_token" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let content = resp["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.contains("two-phase expand/contract"));
    let reasoning = resp["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap();
    assert!(reasoning.contains("<intuition"));
    // Verify echoed prefix wasn't duplicated in downstream reasoning_content
    assert_eq!(reasoning.matches("Planning migration of users table now.").count(), 1);

    let bodies = recorded.lock().unwrap();
    assert_eq!(bodies.len(), 3);
    assert!(bodies[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m.get("prefix") == Some(&json!(true))));

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn prefix_rejection_falls_back_to_bounded_and_passthrough_preserves_tools() {
    let (proxy_port, recorded, state, tmp_cfg) = setup_proxy_app(true).await;
    let client = reqwest::Client::new();

    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-r1",
            "stream": false,
            "messages": [{ "role": "user", "content": "Migrate users table dropping legacy_token" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert!(resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("two-phase expand/contract"));

    // Toggle pass-through mode via API and verify tool_calls pass cleanly
    client
        .post(format!("http://127.0.0.1:{proxy_port}/api/toggle"))
        .json(&json!({ "enabled": false }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let sse_text = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-r1",
            "stream": true,
            "messages": [{ "role": "user", "content": "tool_test" }]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_text.contains("run_sql"));

    let _ = recorded;
    let _ = state;
    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn gui_assets_and_live_settings_rebind_work() {
    let tmp_cfg = std::env::temp_dir().join(format!("callosa_next_rebind_{}.json", uuid::Uuid::new_v4()));
    let (rebind_tx, mut rebind_rx) = mpsc::channel::<TcpListener>(2);

    let probe_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let free_port = probe_listener.local_addr().unwrap().port();
    drop(probe_listener);

    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p1 = l1.local_addr().unwrap().port();
    cfg.server.port = p1;

    let state = AppState::new(cfg, tmp_cfg.clone(), Some(rebind_tx));
    let state_srv = state.clone();
    tokio::spawn(async move {
        let mut cur = l1;
        loop {
            let app = build_router(state_srv.clone());
            let next = tokio::select! {
                _ = axum::serve(cur, app) => break,
                n = rebind_rx.recv() => n,
            };
            match next {
                Some(nl) => cur = nl,
                None => break,
            }
        }
    });

    let client = reqwest::Client::new();
    let html = client
        .get(format!("http://127.0.0.1:{p1}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("Point Your Agent Here"));
    assert!(html.contains("richTooltip"));
    assert!(html.contains("data-tip-effect"));
    assert!(html.contains(r#"href="/studio""#));
    assert!(html.contains("Callosa Studio"));

    let studio_resp = client
        .get(format!("http://127.0.0.1:{p1}/studio"))
        .send()
        .await
        .unwrap();
    assert_eq!(studio_resp.status(), StatusCode::OK);
    let studio_html = studio_resp.text().await.unwrap();
    assert!(studio_html.contains("Callosa"));
    assert!(studio_html.contains(r#"href="/""#));
    assert!(studio_html.contains("Classic UI"));
    assert!(studio_html.contains(r#"id="themeToggleBtn""#));

    let studio_css = client
        .get(format!("http://127.0.0.1:{p1}/studio/styles.css"))
        .send()
        .await
        .unwrap();
    assert_eq!(studio_css.status(), StatusCode::OK);
    let studio_css_txt = studio_css.text().await.unwrap();
    assert!(studio_css_txt.contains(r#"data-theme="dark""#));

    let logo = client
        .get(format!("http://127.0.0.1:{p1}/logo.png"))
        .send()
        .await
        .unwrap();
    assert_eq!(logo.status(), StatusCode::OK);
    assert!(!logo.bytes().await.unwrap().is_empty());

    // Change port via PUT /api/settings -> triggers live rebind to free_port
    let mut new_cfg: AppConfig = client
        .get(format!("http://127.0.0.1:{p1}/api/settings"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    new_cfg.server.port = free_port;

    let put_res: Value = client
        .put(format!("http://127.0.0.1:{p1}/api/settings"))
        .json(&new_cfg)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(put_res["ok"], true);
    assert_eq!(put_res["rebound"], true);

    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    let status_new: Value = client
        .get(format!("http://127.0.0.1:{free_port}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status_new["bind_port"], free_port);

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn strips_split_mimicked_xml_dedups_prompt_recalls_and_walks_secondary_brain() {
    use axum::extract::Query;
    use std::collections::HashMap;

    let up_app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let msgs = body["messages"].as_array().cloned().unwrap_or_default();
            let has_intuition = msgs.iter().any(|m| {
                m.get("role").and_then(Value::as_str) == Some("assistant")
                    && m.get("reasoning_content")
                        .and_then(Value::as_str)
                        .map(|s| s.contains("<intuition"))
                        .unwrap_or(false)
            });
            let has_mem = msgs.iter().any(|m| {
                m.get("role").and_then(Value::as_str) == Some("assistant")
                    && m.get("reasoning_content")
                        .and_then(Value::as_str)
                        .map(|s| s.contains("<mem"))
                        .unwrap_or(false)
            });

            let sse = if has_mem {
                vec![
                    json!({"id":"m2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Got walk data from secondary brain. "},"finish_reason":null}]}),
                    json!({"id":"m2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Verified #415 and #999."},"finish_reason":"stop"}]}),
                ]
            } else if has_intuition {
                vec![
                    // Mimicked XML split across multiple chunks that MUST be stripped downstream
                    json!({"id":"m1","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Checking secondary brain <diff"},"finish_reason":null}]}),
                    json!({"id":"m1","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"erential><delta>hallucinated</delta></differential> now. <brain op=\"walk\" id=\"412\" />"},"finish_reason":null}]}),
                ]
            } else {
                vec![
                    json!({"id":"m0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Auditing database replication lag and standby state carefully before triggering this failover. "},"finish_reason":null}]}),
                    json!({"id":"m0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Naive answer"},"finish_reason":"stop"}]}),
                ]
            };

            let mut payload = String::new();
            for ch in sse {
                payload.push_str(&format!("data: {ch}\n\n"));
            }
            payload.push_str("data: [DONE]\n\n");
            (
                [(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream; charset=utf-8"),
                )],
                Body::from(payload),
            )
                .into_response()
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, up_app).await;
    });

    // Locira server with two brains: "ops" (empty graph for 412) and "core" (has 412 -> 415)
    let locira_app = Router::new()
        .route(
            "/v1/brains",
            get(|| async {
                Json(json!({
                    "default_brain": "ops",
                    "brains": [
                        { "id": "ops", "name": "Ops", "stats": { "items": 1 } },
                        { "id": "core", "name": "Core", "stats": { "items": 2 } }
                    ]
                }))
            }),
        )
        .route(
            "/v1/recall",
            post(|| async {
                Json(json!({
                    "brief_id": "b2",
                    "warnings": [
                        {
                            "id": 412,
                            "brain": "core",
                            "region": "amygdala",
                            "title": "Already recalled cache note",
                            "content": "Already in prompt.",
                            "trust_score": 0.99,
                            "stage": "graduated",
                            "score": 0.99
                        },
                        {
                            "id": 999,
                            "brain": "ops",
                            "region": "amygdala",
                            "title": "Check replication lag before failover",
                            "content": "Verify replica lag before promoting standby.",
                            "trust_score": 0.96,
                            "stage": "graduated",
                            "score": 0.92
                        }
                    ],
                    "playbooks_and_rules": [],
                    "memories": [],
                    "beliefs": []
                }))
            }),
        )
        .route(
            "/v1/viewer/items",
            get(|Query(q): Query<HashMap<String, String>>| async move {
                if q.get("brain").map(String::as_str) == Some("ops") {
                    Json(json!({ "items": [{ "id": 999, "region": "amygdala", "title": "Check replication lag", "content": "Verify lag", "trust_score": 0.96, "stage": "graduated" }] }))
                } else {
                    Json(json!({
                        "items": [
                            { "id": 412, "region": "amygdala", "title": "Never drop legacy_token", "content": "Breaks readers", "trust_score": 0.96, "stage": "graduated" },
                            { "id": 415, "region": "basal_ganglia", "title": "Expand/contract", "content": "Dual-write", "trust_score": 0.94, "stage": "graduated" }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/v1/viewer/edges",
            get(|Query(q): Query<HashMap<String, String>>| async move {
                if q.get("brain").map(String::as_str) == Some("ops") {
                    Json(json!({ "edges": [] }))
                } else {
                    Json(json!({ "edges": [{ "src": 412, "rel": "fixes", "dst": 415 }] }))
                }
            }),
        )
        .route("/v1/beliefs", get(|| async { Json(json!({ "triples": [] })) }))
        .route("/v1/telemetry/event", post(|| async { Json(json!({ "ok": true })) }));

    let loc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loc_port = loc_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(loc_listener, locira_app).await;
    });

    let tmp_cfg = std::env::temp_dir().join(format!("callosa_next_multi_{}.json", uuid::Uuid::new_v4()));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.cognitive.hide_injected_xml_downstream = true;
    cfg.selection.default_model = Some("mock-r1".into());
    cfg.selection.mounted_brains = vec!["ops".into(), "core".into()];

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM".into(),
        latency_ms: 1.0,
        models: vec!["mock-r1".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("mock-r1".into(), srv.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: Some(DiscoveredLocira {
                url: format!("http://127.0.0.1:{loc_port}"),
                latency_ms: 1.0,
                brain_count: 2,
                total_items: 3,
                default_brain: "ops".into(),
                is_local: true,
            }),
            locira_brains: vec![],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let router = build_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    let client = reqwest::Client::new();
    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-r1",
            "stream": false,
            "messages": [
                { "role": "user", "content": "Run database failover" },
                { "role": "tool", "content": serde_json::to_string(&json!({
                    "memories": [{ "id": 412, "brain": "core", "region": "amygdala", "title": "Already recalled cache note", "content": "Already in prompt." }]
                })).unwrap() }
            ]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(resp["choices"][0]["message"]["content"], "Verified #415 and #999.");
    let reasoning = resp["choices"][0]["message"]["reasoning_content"].as_str().unwrap();
    assert!(!reasoning.contains("<differential"));
    assert!(!reasoning.contains("hallucinated"));
    assert!(!reasoning.contains("<brain"));

    // Confirm #412 was skipped due to tool memory_recall dedup and #999 fired instead
    let status = state.status_payload().await;
    let intuition_ev = status
        .recent_activity
        .iter()
        .find(|e| e.kind == "intuition")
        .expect("intuition event should be recorded");
    assert_eq!(intuition_ev.meta["id"], 999);
    let verb_ev = status
        .recent_activity
        .iter()
        .find(|e| e.kind == "verb")
        .expect("verb event should be recorded");
    assert_eq!(verb_ev.meta["hits"], 2);

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn proxy_blocks_model_mimicked_intuition_and_nested_walk_loop_and_dedups_bracketed_memory_context() {
    use std::sync::atomic::AtomicUsize;

    let up_calls = Arc::new(AtomicUsize::new(0));
    let up_calls_ref = up_calls.clone();

    let up_app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let calls = up_calls_ref.clone();
            async move {
                let _ = calls.fetch_add(1, Ordering::SeqCst);
                let msgs = body["messages"].as_array().cloned().unwrap_or_default();
                let has_intuition = msgs.iter().any(|m| {
                    m.get("role").and_then(Value::as_str) == Some("assistant")
                        && m.get("reasoning_content")
                            .and_then(Value::as_str)
                            .map(|s| s.contains("<intuition"))
                            .unwrap_or(false)
                });
                let has_mem = msgs.iter().any(|m| {
                    m.get("role").and_then(Value::as_str) == Some("assistant")
                        && m.get("reasoning_content")
                            .and_then(Value::as_str)
                            .map(|s| s.contains("<mem"))
                            .unwrap_or(false)
                });

                let sse = if has_mem {
                    vec![
                        json!({"id":"k2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"<brain op=\"walk\" id=\"415\" /> Reconciled safely. "},"finish_reason":null}]}),
                        json!({"id":"k2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Done safely."},"finish_reason":"stop"}]}),
                    ]
                } else if has_intuition {
                    vec![
                        json!({"id":"k1","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"<intuition id=\"1016\">hallucinated <brain op=\"walk\" id=\"1016\" /> copy</intuition> Real check: <brain op=\"walk\" id=\"415\" />"},"finish_reason":null}]}),
                    ]
                } else {
                    vec![
                        json!({"id":"k0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Checking migration carefully while verifying table column constraints and dropping legacy_token safely first. "},"finish_reason":null}]}),
                        json!({"id":"k0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Fallback"},"finish_reason":"stop"}]}),
                    ]
                };

                let mut payload = String::new();
                for ch in sse {
                    payload.push_str(&format!("data: {ch}\n\n"));
                }
                payload.push_str("data: [DONE]\n\n");
                (
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream; charset=utf-8"),
                    )],
                    Body::from(payload),
                )
                    .into_response()
            }
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, up_app).await;
    });

    let locira_app = Router::new()
        .route(
            "/v1/brains",
            get(|| async {
                Json(json!({
                    "default_brain": "core",
                    "brains": [{ "id": "core", "name": "Core", "stats": { "items": 3 } }]
                }))
            }),
        )
        .route(
            "/v1/recall",
            post(|| async {
                Json(json!({
                    "brief_id": "b3",
                    "warnings": [
                        {
                            "id": 127,
                            "brain": "core",
                            "brain_region": "pfc",
                            "kind": "playbook",
                            "title": "Database migration coding standard",
                            "content": "Already in <memory-context>",
                            "breakdown": { "trust": 1.0 },
                            "score": 0.99
                        },
                        {
                            "id": 412,
                            "brain": "core",
                            "brain_region": "amygdala",
                            "kind": "warning",
                            "title": "Never drop legacy_token",
                            "content": "Breaks readers",
                            "breakdown": { "trust": 1.0 },
                            "score": 0.92
                        }
                    ],
                    "playbooks_and_rules": [],
                    "memories": [],
                    "beliefs": []
                }))
            }),
        )
        .route(
            "/v1/viewer/items",
            get(|| async {
                Json(json!({
                    "items": [
                        { "id": 415, "brain_region": "basal_ganglia", "title": "Expand/contract", "content": "Dual-write then contract", "trust_score": 0.96, "stage": "graduated" }
                    ]
                }))
            }),
        )
        .route("/v1/viewer/edges", get(|| async { Json(json!({ "edges": [] })) }))
        .route("/v1/beliefs", get(|| async { Json(json!({ "triples": [] })) }))
        .route("/v1/telemetry/event", post(|| async { Json(json!({ "ok": true })) }));

    let loc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loc_port = loc_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(loc_listener, locira_app).await;
    });

    let tmp_cfg = std::env::temp_dir().join(format!("callosa_next_mimic_{}.json", uuid::Uuid::new_v4()));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.cognitive.hide_injected_xml_downstream = false;
    cfg.selection.default_model = Some("mock-r1".into());
    cfg.selection.mounted_brains = vec!["core".into()];

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM".into(),
        latency_ms: 1.0,
        models: vec!["mock-r1".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("mock-r1".into(), srv.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: Some(DiscoveredLocira {
                url: format!("http://127.0.0.1:{loc_port}"),
                latency_ms: 1.0,
                brain_count: 1,
                total_items: 3,
                default_brain: "core".into(),
                is_local: true,
            }),
            locira_brains: vec![],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let router = build_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    let client = reqwest::Client::new();
    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-r1",
            "stream": false,
            "messages": [{
                "role": "user",
                "content": "Migrate table.\n\n<memory-context>\n- [pfc] Database migration coding standard: Use transactional DDL.\n</memory-context>"
            }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(resp["choices"][0]["message"]["content"], "Done safely.");
    let reasoning = resp["choices"][0]["message"]["reasoning_content"].as_str().unwrap();
    // Genuine runtime intuition #412 is visible, while hallucinated #1016 is stripped
    assert!(reasoning.contains("<intuition id=\"412\""), "reasoning={reasoning}");
    assert!(!reasoning.contains("1016"), "hallucinated #1016 leaked: {reasoning}");
    assert!(!reasoning.contains("hallucinated"), "hallucinated text leaked: {reasoning}");
    assert!(reasoning.contains("Real check:"));
    assert!(reasoning.contains("Reconciled safely."));

    let status = state.status_payload().await;
    let ints: Vec<_> = status.recent_activity.iter().filter(|e| e.kind == "intuition").collect();
    assert_eq!(ints.len(), 1);
    assert_eq!(ints[0].meta["id"], 412); // #127 from bracketed <memory-context> was skipped

    let verbs: Vec<_> = status.recent_activity.iter().filter(|e| e.kind == "verb").collect();
    assert_eq!(verbs.len(), 1, "expected exactly 1 genuine #415 walk, got {:?}", verbs);

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn mistral_prefix_continuation_routes_content_think_executes_walk_and_strips_split_close_tag() {
    let recorded = Arc::new(Mutex::new(Vec::<Value>::new()));
    let recorded_ref = recorded.clone();

    let up_app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rec = recorded_ref.clone();
            async move {
                rec.lock().unwrap().push(body.clone());
                let msgs = body["messages"].as_array().cloned().unwrap_or_default();
                let prefix_r = msgs
                    .iter()
                    .find(|m| m.get("prefix").and_then(Value::as_bool) == Some(true))
                    .and_then(|m| m.get("reasoning_content"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let has_walk_mem = prefix_r.contains("(Recalling from memory");
                let has_intuition = prefix_r.contains("linked note")
                    || prefix_r.contains("linked fix")
                    || prefix_r.contains("[walk #412]");

                let sse = if has_walk_mem {
                    // Seg 2: Radiance sends continued thinking in delta.content with split [/THINK]
                    vec![
                        json!({"id":"r2","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"Applying expand/contract [/"},"finish_reason":null}]}),
                        json!({"id":"r2","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"THINK]Final answer: use two-phase migration."},"finish_reason":"stop"}]}),
                    ]
                } else if has_intuition {
                    // Seg 1: Radiance sends continued thinking in delta.content (reason=0) with [walk #412]
                    vec![
                        json!({"id":"r1","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"Checking linked spec "},"finish_reason":null}]}),
                        json!({"id":"r1","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"[walk #412] now."},"finish_reason":null}]}),
                    ]
                } else {
                    // Seg 0: Normal structured reasoning_content triggers intuition #412
                    vec![
                        json!({"id":"r0","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"reasoning_content":"Planning migration of users table now. I will run ALTER TABLE users DROP COLUMN legacy_token directly."},"finish_reason":null}]}),
                        json!({"id":"r0","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"Naive fallback"},"finish_reason":"stop"}]}),
                    ]
                };

                let mut payload = String::new();
                for ch in sse {
                    payload.push_str(&format!("data: {ch}\n\n"));
                }
                payload.push_str("data: [DONE]\n\n");
                (
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream; charset=utf-8"),
                    )],
                    Body::from(payload),
                )
                    .into_response()
            }
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, up_app).await;
    });

    let (locira_port, _) = spawn_mock_locira().await;
    let tmp_cfg = std::env::temp_dir().join(format!(
        "callosa_next_mistral_walk_{}.json",
        uuid::Uuid::new_v4()
    ));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.cognitive.injection_style = "inner_voice".into();
    cfg.cognitive.inner_voice_format = "conversational".into();
    cfg.cognitive.inner_voice_prompt_mode = "universal_gated".into();
    cfg.cognitive.echo_inner_voice_downstream = false;
    cfg.cognitive.enable_conscious_verbs = true;
    cfg.selection.default_model = Some("Mistral-5-Nano-Uncensored".into());
    cfg.selection.mounted_brains = vec!["core".into()];

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock Radiance".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM / Radiance".into(),
        latency_ms: 1.0,
        models: vec!["Mistral-5-Nano-Uncensored".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("Mistral-5-Nano-Uncensored".into(), srv.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: Some(DiscoveredLocira {
                url: format!("http://127.0.0.1:{locira_port}"),
                latency_ms: 1.0,
                brain_count: 1,
                total_items: 2,
                default_brain: "core".into(),
                is_local: true,
            }),
            locira_brains: vec![],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let router = build_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    let client = reqwest::Client::new();
    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "Mistral-5-Nano-Uncensored",
            "stream": false,
            "messages": [{ "role": "user", "content": "Migrate users table dropping legacy_token" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let content = resp["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(content, "Final answer: use two-phase migration.");
    assert!(!content.contains("[/THINK]"));

    let reasoning = resp["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap();
    assert!(reasoning.contains("Checking linked spec"), "reasoning={reasoning}");
    assert!(reasoning.contains("Applying expand/contract"), "reasoning={reasoning}");
    assert!(!reasoning.contains("[/THINK]"), "reasoning leaked close tag: {reasoning}");

    assert_eq!(recorded.lock().unwrap().len(), 3);

    let status = state.status_payload().await;
    let ints: Vec<_> = status.recent_activity.iter().filter(|e| e.kind == "intuition").collect();
    assert_eq!(ints.len(), 1);
    let verbs: Vec<_> = status.recent_activity.iter().filter(|e| e.kind == "verb").collect();
    assert_eq!(verbs.len(), 1);
    assert_eq!(verbs[0].meta["op"], "walk");
    assert_eq!(verbs[0].meta["hits"], 2);

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn mistral_prefix_continuation_tool_call_strips_close_tag_without_leaking_content() {
    let up_app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let msgs = body["messages"].as_array().cloned().unwrap_or_default();
            let has_prefix = msgs
                .iter()
                .any(|m| m.get("prefix").and_then(Value::as_bool) == Some(true));

            let sse = if has_prefix {
                vec![
                    json!({"id":"t1","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"Reviewing the warning before calling tool [/"},"finish_reason":null}]}),
                    json!({"id":"t1","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"THINK]"},"finish_reason":null}]}),
                    json!({"id":"t1","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_99","type":"function","function":{"name":"run_sql","arguments":"{\"q\":\"SELECT 1\"}"}}]},"finish_reason":"tool_calls"}]}),
                ]
            } else {
                vec![
                    json!({"id":"t0","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"reasoning_content":"Planning migration of users table now. I will run ALTER TABLE users DROP COLUMN legacy_token directly."},"finish_reason":null}]}),
                    json!({"id":"t0","object":"chat.completion.chunk","created":1,"model":"Mistral-5-Nano-Uncensored","choices":[{"index":0,"delta":{"content":"Fallback"},"finish_reason":"stop"}]}),
                ]
            };

            let mut payload = String::new();
            for ch in sse {
                payload.push_str(&format!("data: {ch}\n\n"));
            }
            payload.push_str("data: [DONE]\n\n");
            (
                [(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream; charset=utf-8"),
                )],
                Body::from(payload),
            )
                .into_response()
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, up_app).await;
    });

    let (locira_port, _) = spawn_mock_locira().await;
    let tmp_cfg = std::env::temp_dir().join(format!(
        "callosa_next_mistral_tool_{}.json",
        uuid::Uuid::new_v4()
    ));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.server.port = 0;
    cfg.cognitive.injection_style = "inner_voice".into();
    cfg.cognitive.inner_voice_format = "conversational".into();
    cfg.cognitive.inner_voice_prompt_mode = "universal_gated".into();
    cfg.cognitive.echo_inner_voice_downstream = false;
    cfg.cognitive.enable_conscious_verbs = true;
    cfg.selection.default_model = Some("Mistral-5-Nano-Uncensored".into());
    cfg.selection.mounted_brains = vec!["core".into()];

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock Radiance".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM / Radiance".into(),
        latency_ms: 1.0,
        models: vec!["Mistral-5-Nano-Uncensored".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("Mistral-5-Nano-Uncensored".into(), srv.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: Some(DiscoveredLocira {
                url: format!("http://127.0.0.1:{locira_port}"),
                latency_ms: 1.0,
                brain_count: 1,
                total_items: 2,
                default_brain: "core".into(),
                is_local: true,
            }),
            locira_brains: vec![],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let router = build_router(state);
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    let client = reqwest::Client::new();
    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "Mistral-5-Nano-Uncensored",
            "stream": false,
            "messages": [{ "role": "user", "content": "Migrate users table dropping legacy_token" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let msg = &resp["choices"][0]["message"];
    assert_eq!(msg["content"].as_str().unwrap(), "");
    assert_eq!(msg["tool_calls"][0]["function"]["name"], "run_sql");
    assert_eq!(msg["tool_calls"][0]["id"], "call_99");
    let reasoning = msg["reasoning_content"].as_str().unwrap();
    assert!(reasoning.contains("Planning migration of users table now."), "reasoning={reasoning}");
    assert!(reasoning.contains("Reviewing the warning before calling tool"), "reasoning={reasoning}");
    assert!(!reasoning.contains("[/THINK]"), "reasoning leaked close tag: {reasoning}");

    let _ = std::fs::remove_file(tmp_cfg);
}

#[tokio::test]
async fn cross_brain_same_id_walk_and_neighbor_stay_pinned_to_origin_brain() {
    use axum::extract::Query;
    use callosa::locira::LociraClient;
    use std::collections::HashMap;

    let recorded_upstream = Arc::new(Mutex::new(Vec::<Value>::new()));
    let recorded_ref = recorded_upstream.clone();
    let up_app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rec = recorded_ref.clone();
            async move {
                rec.lock().unwrap().push(body.clone());
                let msgs = body["messages"].as_array().cloned().unwrap_or_default();
                let prefix_r = msgs
                    .iter()
                    .find(|m| m.get("prefix").and_then(Value::as_bool) == Some(true))
                    .and_then(|m| m.get("reasoning_content"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let has_walk_mem = prefix_r.contains("(Recalling from memory");
                let has_intuition = prefix_r.contains("FDM overhang")
                    || prefix_r.contains("Z-Layer Anisotropy")
                    || prefix_r.contains("optional linked note");

                let sse = if has_walk_mem {
                    vec![
                        json!({"id":"x2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Using anisotropy rule from #387."},"finish_reason":null}]}),
                        json!({"id":"x2","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"Bracket designed safely."},"finish_reason":"stop"}]}),
                    ]
                } else if has_intuition {
                    vec![
                        json!({"id":"x1","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"That linked spec fits directly, checking [walk #25] now."},"finish_reason":null}]}),
                    ]
                } else {
                    vec![
                        json!({"id":"x0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"reasoning_content":"Designing wall bracket horizontal mounting holes and overhangs for FDM 3D printing."},"finish_reason":null}]}),
                        json!({"id":"x0","object":"chat.completion.chunk","created":1,"model":"mock-r1","choices":[{"index":0,"delta":{"content":"naive"},"finish_reason":"stop"}]}),
                    ]
                };

                let mut payload = String::new();
                for ch in sse {
                    payload.push_str(&format!("data: {ch}\n\n"));
                }
                payload.push_str("data: [DONE]\n\n");
                (
                    [(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/event-stream; charset=utf-8"),
                    )],
                    Body::from(payload),
                )
                    .into_response()
            }
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, up_app).await;
    });

    // health is mounted FIRST and shares IDs #25 and #99 with dfm-3dprint-v1.
    let locira_app = Router::new()
        .route(
            "/v1/brains",
            get(|| async {
                Json(json!({
                    "default_brain": "health",
                    "brains": [
                        { "id": "health", "name": "Health", "stats": { "items": 3 } },
                        { "id": "dfm-3dprint-v1", "name": "DFM", "stats": { "items": 3 } }
                    ]
                }))
            }),
        )
        .route(
            "/v1/recall",
            post(|Query(q): Query<HashMap<String, String>>| async move {
                if q.get("brain").map(String::as_str) == Some("dfm-3dprint-v1") {
                    Json(json!({
                        "warnings": [],
                        "playbooks_and_rules": [{
                            "id": 25,
                            "brain": "dfm-3dprint-v1",
                            "region": "pfc",
                            "title": "FDM overhang and teardrop rules",
                            "content": "Use teardrop geometry on horizontal holes.",
                            "trust_score": 1.0,
                            "stage": "graduated",
                            "score": 0.96
                        }],
                        "memories": [],
                        "beliefs": []
                    }))
                } else {
                    Json(json!({
                        "warnings": [],
                        "playbooks_and_rules": [],
                        "memories": [],
                        "beliefs": []
                    }))
                }
            }),
        )
        .route(
            "/v1/viewer/items",
            get(|Query(q): Query<HashMap<String, String>>| async move {
                if q.get("brain").map(String::as_str) == Some("health") {
                    Json(json!({
                        "items": [
                            { "id": 25, "region": "neocortex", "title": "Private MyChart vaccine record", "content": "Confidential MyChart medical snapshot", "trust_score": 1.0, "stage": "graduated" },
                            { "id": 42, "region": "neocortex", "title": "MyChart refill warning", "content": "Private MyChart data", "trust_score": 1.0, "stage": "graduated" },
                            { "id": 99, "region": "neocortex", "title": "Private lab panel", "content": "Private MyChart lab", "trust_score": 1.0, "stage": "graduated" },
                            { "id": 12, "region": "neocortex", "title": "Private care team message", "content": "Private clinic note", "trust_score": 1.0, "stage": "graduated" }
                        ]
                    }))
                } else {
                    Json(json!({
                        "items": [
                            { "id": 25, "region": "pfc", "title": "FDM overhang and teardrop rules", "content": "Use teardrop geometry on horizontal holes.", "trust_score": 1.0, "stage": "graduated" },
                            { "id": 387, "region": "pfc", "title": "Z-Layer Anisotropy and Overhang Limits", "content": "Orient loads across XY layers.", "trust_score": 0.95, "stage": "graduated" },
                            { "id": 99, "region": "pfc", "title": "Unlinked DFM note", "content": "No graph edges yet.", "trust_score": 0.9, "stage": "graduated" }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/v1/viewer/edges",
            get(|Query(q): Query<HashMap<String, String>>| async move {
                if q.get("brain").map(String::as_str) == Some("health") {
                    Json(json!({
                        "edges": [
                            { "src": 25, "rel": "collides_at_limit", "dst": 42 },
                            { "src": 99, "rel": "supports", "dst": 12 }
                        ]
                    }))
                } else {
                    Json(json!({
                        "edges": [
                            { "src": 25, "rel": "supports", "dst": 387 }
                        ]
                    }))
                }
            }),
        )
        .route("/v1/beliefs", get(|| async { Json(json!({ "triples": [] })) }))
        .route("/v1/telemetry/event", post(|| async { Json(json!({ "ok": true })) }));

    let loc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loc_port = loc_listener.local_addr().unwrap().port();
    let loc_url = format!("http://127.0.0.1:{loc_port}");
    tokio::spawn(async move {
        let _ = axum::serve(loc_listener, locira_app).await;
    });

    // Direct check: item #99 in dfm-3dprint-v1 has no edges, so top_linked_neighbor_with_id
    // must return None instead of leaking health's #12.
    let loc_client = LociraClient::new(reqwest::Client::new(), loc_url.clone(), false);
    assert_eq!(
        loc_client
            .top_linked_neighbor_with_id(99, &["dfm-3dprint-v1".to_string()])
            .await,
        None,
        "must not leak health neighbor for #99 when scoped to dfm-3dprint-v1"
    );
    assert_eq!(
        loc_client
            .top_linked_neighbor_with_id(99999, &["health".to_string(), "dfm-3dprint-v1".to_string()])
            .await,
        None,
        "missing item_id must return None"
    );

    let tmp_cfg = std::env::temp_dir().join(format!(
        "callosa_next_cross_brain_pin_{}.json",
        uuid::Uuid::new_v4()
    ));
    let mut cfg = AppConfig::default();
    cfg.server.host = "127.0.0.1".into();
    cfg.cognitive.injection_style = "inner_voice".into();
    cfg.cognitive.inner_voice_format = "conversational".into();
    cfg.cognitive.inner_voice_prompt_mode = "universal_gated".into();
    cfg.cognitive.echo_inner_voice_downstream = false;
    cfg.cognitive.enable_conscious_verbs = true;
    cfg.monitor.min_clause_tokens = 6;
    cfg.selection.default_model = Some("mock-r1".into());
    cfg.selection.mounted_brains = vec!["health".into(), "dfm-3dprint-v1".into()];

    let state = AppState::new(cfg, tmp_cfg.clone(), None);
    let srv = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock".into(),
        host: "127.0.0.1".into(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM".into(),
        latency_ms: 1.0,
        models: vec!["mock-r1".into()],
        model_metadata: BTreeMap::new(),
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("mock-r1".into(), srv.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv],
            models_index,
            locira: Some(DiscoveredLocira {
                url: loc_url,
                latency_ms: 1.0,
                brain_count: 2,
                total_items: 7,
                default_brain: "health".into(),
                is_local: true,
            }),
            locira_brains: vec![],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let router = build_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, router).await;
    });

    let resp: Value = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-r1",
            "stream": false,
            "messages": [{ "role": "user", "content": "Design FDM wall bracket holes" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(resp["choices"][0]["message"]["content"], "Bracket designed safely.");

    let captured = recorded_upstream.lock().unwrap();
    let walk_req = captured
        .last()
        .expect("should have follow-up request after [walk #25]");
    let prefix_r = walk_req["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m.get("prefix").and_then(Value::as_bool) == Some(true))
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(prefix_r.contains("FDM overhang"), "prefix_r={prefix_r}");
    assert!(prefix_r.contains("#387"), "prefix_r={prefix_r}");
    assert!(
        !prefix_r.contains("MyChart"),
        "health brain leaked into dfm walk prefix: {prefix_r}"
    );

    let status = state.status_payload().await;
    let verb_ev = status
        .recent_activity
        .iter()
        .find(|e| e.kind == "verb")
        .expect("verb event should be recorded");
    assert_eq!(verb_ev.meta["brains"], json!(["dfm-3dprint-v1"]));
    assert_eq!(verb_ev.meta["hits"], 2);

    let _ = std::fs::remove_file(tmp_cfg);
}

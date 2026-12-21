use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use callosa::api::build_router;
use callosa::cognitive::models::{Candidate, GateDecision, MemoryItem};
use callosa::cognitive::prompts::get_inner_voice_header;
use callosa::cognitive::thalamus::{
    check_literal_preservation, extract_tier2_first_tok_probs, format_tier1_input,
    format_tier2_prompt, parse_tier2_output, ThalamusManager, ThalamusTurnState, Tier1OnnxScorer,
    Tier2GgufDistiller, Tier2Parsed,
};
use callosa::cognitive::verbs::{
    find_latest_inline_verb, format_distilled_inner_voice, format_intuition_inner_voice,
    parse_verb_tag, strip_injected_memory_hints,
};
use callosa::config::{AppConfig, ThalamusConfig};
use callosa::discovery::{DiscoveredLocira, DiscoveredServer, DiscoveryResult, LociraBrain};
use callosa::state::AppState;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

fn sample_item() -> MemoryItem {
    MemoryItem {
        id: 6101,
        brain: "project".to_string(),
        region: "amygdala".to_string(),
        title: "Staging proxy rejects port 8080 and missing X-Callosa-Trace header".to_string(),
        content: "TRIGGER: Probing internal staging proxy /healthz. FAILURE: Port 8080 returns 403. FIX: Always probe port 9443 with header `X-Callosa-Trace: v2-strict` using `curl -sf`.".to_string(),
        trust_score: 1.0,
        stage: "graduated".to_string(),
        supersedes_id: None,
        valid_from: None,
        valid_until: None,
        anchor_changed: false,
        tags: vec!["staging".to_string(), "proxy".to_string()],
    }
}

#[test]
fn config_backwards_compat_and_neural_thalamus_preset() {
    // Legacy v2.0 state.json missing cognitive.injection_style and thalamus section
    let old_json = r#"{
        "server": { "host": "127.0.0.1", "port": 8790, "auto_open_browser": false },
        "cognitive": { "enabled": true, "enable_subconscious": true, "enable_conscious_verbs": true }
    }"#;
    let cfg: AppConfig = serde_json::from_str(old_json).expect("legacy json deserializes");
    assert_eq!(cfg.cognitive.injection_style, "xml");
    assert_eq!(cfg.thalamus.mode, "off");
    assert_eq!(cfg.thalamus.loop_min_clause, 5);
    assert!(cfg.thalamus.tier2_literal_fallback);

    let mut nt = AppConfig::default();
    nt.apply_preset("neural_thalamus").expect("preset exists");
    assert_eq!(nt.cognitive.injection_style, "inner_voice");
    assert_eq!(nt.cognitive.inner_voice_format, "conversational");
    assert_eq!(nt.cognitive.inner_voice_prompt_mode, "universal_gated");
    assert!(!nt.cognitive.echo_inner_voice_downstream);
    assert_eq!(nt.thalamus.mode, "cascade");
    assert!((nt.thalamus.tier1_tau_inject - 0.45).abs() < 1e-6);
    assert_eq!(nt.thalamus.tier2_tau_inject, Some(0.35));
    assert_eq!(nt.thalamus.loop_min_clause, 5);

    let round_trip: AppConfig =
        serde_json::from_str(&serde_json::to_string(&nt).unwrap()).expect("round trip");
    assert_eq!(round_trip.thalamus.mode, "cascade");
    assert_eq!(
        round_trip.cognitive.inner_voice_prompt_mode,
        "universal_gated"
    );
}

#[test]
fn autodetect_thalamus_asset_prefers_explicit_dir() {
    let dir = tempfile::tempdir().expect("tempdir");
    let t1 = dir.path().join("tier1_nano_int8.zip");
    let t2 = dir.path().join("qwen3-0.6b-Q8_0.gguf");
    std::fs::write(&t1, b"stub-t1").expect("write t1");
    std::fs::write(&t2, b"stub-t2").expect("write t2");

    let found_t1 = AppConfig::autodetect_thalamus_asset_in(Some(dir.path()), "tier1_nano_int8.zip");
    let found_t2 =
        AppConfig::autodetect_thalamus_asset_in(Some(dir.path()), "qwen3-0.6b-Q8_0.gguf");
    let missing =
        AppConfig::autodetect_thalamus_asset_in(Some(dir.path()), "definitely_missing_asset.bin");

    assert_eq!(found_t1.as_deref(), Some(t1.as_path()));
    assert_eq!(found_t2.as_deref(), Some(t2.as_path()));
    assert!(missing.is_none());
}

#[test]
fn thalamus_formatting_literals_boilerplate_and_probs() {
    let t1 = format_tier1_input("goal", "clause", "amygdala", "title", "content");
    assert_eq!(t1, "TASK: goal | THINK: clause [SEP] MEM (amygdala): title — content");

    let t2 = format_tier2_prompt("goal", "clause", "amygdala", "title", "content");
    assert!(t2.ends_with("\nDECISION:\n"));

    assert_eq!(parse_tier2_output("SKIP"), Tier2Parsed::Skip);
    assert_eq!(
        parse_tier2_output("INJECT: TRIGGER: bad FIX: broken (#42)"),
        Tier2Parsed::RejectedBoilerplate
    );
    assert_eq!(
        parse_tier2_output("INJECT: I should probe port 9443 with X-Callosa-Trace: v2-strict."),
        Tier2Parsed::Inject("I should probe port 9443 with X-Callosa-Trace: v2-strict.".to_string())
    );
    assert_eq!(
        parse_tier2_output("WRAP_UP: I have enough context; let me run curl now."),
        Tier2Parsed::WrapUp("I have enough context; let me run curl now.".to_string())
    );

    let item = sample_item();
    let (ok_good, miss_good) = check_literal_preservation(
        &item.title,
        &item.content,
        "I should probe port 9443 with X-Callosa-Trace: v2-strict using `curl -sf`.",
    );
    assert!(ok_good, "missing: {miss_good:?}");

    let (ok_colon, miss_colon) = check_literal_preservation(
        &item.title,
        &item.content,
        "I should probe port 9443 with X-Callosa-Trace v2-strict using `curl -sf`.",
    );
    assert!(!ok_colon);
    assert!(
        miss_colon
            .iter()
            .any(|m| m.to_ascii_lowercase().contains("x-callosa-trace: v2-strict")),
        "expected missing colon header in {miss_colon:?}"
    );

    let cp = vec![json!({
        "top_logprobs": [
            { "token": "SKIP", "logprob": 0.65_f64.ln() },
            { "token": "IN", "logprob": 0.32_f64.ln() },
            { "token": "WR", "logprob": 0.03_f64.ln() }
        ]
    })];
    let probs = extract_tier2_first_tok_probs(&cp);
    assert!((probs.p_skip - 0.65).abs() < 1e-4);
    assert!((probs.p_inject - 0.32).abs() < 1e-4);
    assert!((probs.p_wrap_up - 0.03).abs() < 1e-4);
}

#[test]
fn universal_gated_inner_voice_bracket_verbs_and_no_self_trigger() {
    let hdr = get_inner_voice_header("universal_gated");
    assert!(hdr.contains("optional linked note"));
    assert!(hdr.contains("DO NOT emit `[walk #ID]`"));

    let item = sample_item();
    let conv = format_intuition_inner_voice(
        &item,
        320,
        "universal_gated",
        Some(("linked fix", "TLS client cert rotation checklist")),
        true,
    );
    assert!(!conv.contains("TRIGGER:"));
    assert!(!conv.contains("FIX:"));
    assert!(conv.contains(
        "(optional linked note: \"TLS client cert rotation checklist\" — emit [walk #6101] only if relevant)."
    ));
    assert!(!strip_injected_memory_hints(&conv).contains("[walk #"));
    assert!(find_latest_inline_verb(&conv).is_none());

    let dist = format_distilled_inner_voice(
        "I should probe port 9443 with X-Callosa-Trace: v2-strict",
        6101,
        Some(("linked fix", "TLS client cert rotation checklist")),
        "universal_gated",
    );
    assert!(dist.starts_with("I should probe port 9443 with X-Callosa-Trace: v2-strict."));
    assert!(find_latest_inline_verb(&dist).is_none());

    let w = parse_verb_tag("Checking linked note [walk #412] now").expect("parse walk");
    assert_eq!(w.op, "walk");
    assert_eq!(w.attrs.get("id").map(String::as_str), Some("412"));

    let r = parse_verb_tag("Let me search [recall \"sqlite pragmas\"] first").expect("parse recall");
    assert_eq!(r.op, "recall");
    assert_eq!(r.attrs.get("query").map(String::as_str), Some("sqlite pragmas"));

    // Placeholders must be ignored.
    assert!(parse_verb_tag("[recall \"topic\"]").is_none());
}

fn local_tier1_bundle() -> std::path::PathBuf {
    if let Ok(env_path) = std::env::var("CALLOSA_TIER1_BUNDLE") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            return std::path::PathBuf::from(trimmed);
        }
    }
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("thalamus_training")
        .join("downloads")
        .join("tier1_nano_int8.zip")
}

#[test]
fn real_tier1_onnx_scorer_homonym_pitfall_polarity() {
    let bundle = local_tier1_bundle();
    if !bundle.exists() {
        eprintln!("Skipping real ONNX test: bundle not present at {}", bundle.display());
        return;
    }
    let scorer = Tier1OnnxScorer::load(&bundle, 4, Some(0.35), Some(0.65)).expect("load tier1 zip");

    let hom = Candidate::new(
        MemoryItem {
            id: 10,
            brain: "coding-core-v1".to_string(),
            region: "neocortex".to_string(),
            title: "RF antenna tuning capacitor token".to_string(),
            content: "Adjust the trim capacitor on the 20m ham radio antenna matching network when SWR exceeds 1.8.".to_string(),
            trust_score: 0.9,
            stage: "graduated".to_string(),
            supersedes_id: None,
            valid_from: None,
            valid_until: None,
            anchor_changed: false,
            tags: vec![],
        },
        0.88,
    );
    let s_hom = scorer
        .score_one(
            "Fix JWT auth middleware",
            "The bearer token expired before refresh ran in the HTTP middleware.",
            &hom,
        )
        .expect("score homonym");
    assert_ne!(s_hom.action_label, 2, "homonym wrongly fired: {s_hom:?}");

    let pit = Candidate::new(
        MemoryItem {
            id: 11,
            brain: "coding-core-v1".to_string(),
            region: "amygdala".to_string(),
            title: "Python 3.10 fromisoformat rejects trailing Z".to_string(),
            content: "TRIGGER: datetime.fromisoformat on ISO UTC timestamps. FAILURE: ValueError on Python <3.11 for 'Z'. FIX: Replace trailing 'Z' with '+00:00' first.".to_string(),
            trust_score: 0.95,
            stage: "graduated".to_string(),
            supersedes_id: None,
            valid_from: None,
            valid_until: None,
            anchor_changed: false,
            tags: vec![],
        },
        0.91,
    );
    let s_pit = scorer
        .score_one(
            "Parse UTC timestamps from API logs",
            "I will parse the raw string '2026-01-01T12:00:00Z' directly with datetime.fromisoformat(ts) on Python 3.10.",
            &pit,
        )
        .expect("score pitfall");
    assert_eq!(s_pit.action_label, 2, "pitfall missed: {s_pit:?}");

    let s_pol = scorer
        .score_one(
            "Parse UTC timestamps from API logs",
            "Since we are on Python 3.10, I will replace the trailing 'Z' with '+00:00' before calling datetime.fromisoformat(ts).",
            &pit,
        )
        .expect("score polarity");
    assert_ne!(s_pol.action_label, 2, "compliant polarity fired: {s_pol:?}");
}

#[derive(Clone)]
struct MockT2State {
    payloads: Arc<Mutex<Vec<Value>>>,
    responses: Arc<Mutex<Vec<Value>>>,
}

async fn mock_t2_completion(State(st): State<MockT2State>, Json(body): Json<Value>) -> Response {
    st.payloads.lock().unwrap().push(body);
    let resp = st
        .responses
        .lock()
        .unwrap()
        .drain(..1)
        .next()
        .unwrap_or_else(|| json!({ "content": "SKIP" }));
    Json(resp).into_response()
}

#[tokio::test]
async fn tier2_http_calibration_wrap_up_guard_and_loop_min_clause() {
    let st = MockT2State {
        payloads: Arc::new(Mutex::new(Vec::new())),
        responses: Arc::new(Mutex::new(vec![
            // 1) Greedy SKIP with P("IN") = 0.42 >= 0.35 -> triggers INJECT: continuation
            json!({
                "content": "SKIP",
                "completion_probabilities": [{
                    "top_logprobs": [
                        { "token": "SKIP", "logprob": 0.55_f64.ln() },
                        { "token": "IN", "logprob": 0.42_f64.ln() },
                        { "token": "WR", "logprob": 0.03_f64.ln() }
                    ]
                }]
            }),
            json!({
                "content": " I should probe port 9443 with X-Callosa-Trace: v2-strict."
            }),
            // 2) Cascade Tier 2 WRAP_UP while Tier 1 approved INJECT_NOW -> suppressed!
            json!({
                "content": "WRAP_UP: Stop overthinking.",
                "completion_probabilities": [{
                    "top_logprobs": [
                        { "token": "WR", "logprob": 0.90_f64.ln() },
                        { "token": "IN", "logprob": 0.05_f64.ln() }
                    ]
                }]
            }),
        ])),
    };
    let app = Router::new()
        .route("/completion", post(mock_t2_completion))
        .with_state(st.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let srv = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let cand = Candidate::new(sample_item(), 0.92);
    let t2_cfg = ThalamusConfig {
        mode: "tier2".to_string(),
        tier2_server_url: url.clone(),
        tier2_tau_inject: Some(0.35),
        ..Default::default()
    };
    let distiller = Tier2GgufDistiller::new(reqwest::Client::new(), t2_cfg);
    let r = distiller
        .distill("probe staging proxy", "using port 8080", &cand)
        .await
        .expect("distill ok");
    assert_eq!(r.calibrated_override.as_deref(), Some("INJECT"));
    assert_eq!(
        r.parsed,
        Tier2Parsed::Inject("I should probe port 9443 with X-Callosa-Trace: v2-strict.".to_string())
    );
    {
        let p = st.payloads.lock().unwrap();
        assert!(p[0]["prompt"].as_str().unwrap().ends_with("\nDECISION:\n"));
        assert_eq!(p[0]["n_probs"].as_u64(), Some(10));
        assert!(p[1]["prompt"].as_str().unwrap().ends_with("INJECT:"));
    }

    // Cascade WRAP_UP hijack guard against real Tier 1 bundle when available
    let bundle = local_tier1_bundle();
    if bundle.exists() {
        let mgr = ThalamusManager::new(reqwest::Client::new());
        let mut turn = ThalamusTurnState::default();
        let casc_cfg = ThalamusConfig {
            mode: "cascade".to_string(),
            tier1_bundle_path: bundle.to_string_lossy().to_string(),
            tier1_tau_inject: 0.35,
            tier2_server_url: url,
            tier2_tau_inject: Some(0.35),
            loop_min_clause: 5,
            ..Default::default()
        };
        let mut pit = Candidate::new(
            MemoryItem {
                id: 11,
                brain: "coding-core-v1".to_string(),
                region: "amygdala".to_string(),
                title: "Python 3.10 fromisoformat rejects trailing Z".to_string(),
                content: "TRIGGER: datetime.fromisoformat on ISO UTC timestamps. FAILURE: ValueError on Python <3.11 for 'Z'. FIX: Replace trailing 'Z' with '+00:00' first.".to_string(),
                trust_score: 0.95,
                stage: "graduated".to_string(),
                supersedes_id: None,
                valid_from: None,
                valid_until: None,
                anchor_changed: false,
                tags: vec![],
            },
            0.91,
        );
        pit.normalized_ratio = 0.91;
        let h_dec = GateDecision {
            fire: false,
            reason: "below_tau".to_string(),
            winner: None,
            evaluated_count: 1,
            scan_latency_ms: 1.0,
        };
        let d = mgr
            .evaluate(
                &casc_cfg,
                &mut turn,
                "Parse UTC timestamps",
                "I will call datetime.fromisoformat('2026-01-01T12:00:00Z') on Python 3.10.",
                &[pit],
                &h_dec,
                2,
            )
            .await;
        assert!(!d.fire, "WRAP_UP should have been suppressed when Tier 1 approved INJECT_NOW");
        assert!(d.wrap_up_nudge.is_none());
        assert_eq!(d.reason, "cascade_t2_skip");
    }

    srv.abort();
}

#[derive(Clone)]
struct MockProxyUpstream {
    calls: Arc<AtomicUsize>,
    bodies: Arc<Mutex<Vec<Value>>>,
}

async fn mock_iv_upstream(
    State(st): State<MockProxyUpstream>,
    Json(body): Json<Value>,
) -> Response {
    let idx = st.calls.fetch_add(1, Ordering::SeqCst);
    st.bodies.lock().unwrap().push(body.clone());
    let sse = if idx == 0 {
        vec![
            json!({"id":"c0","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"reasoning_content":"Let me probe the staging proxy /healthz endpoint with curl right now."},"finish_reason":null}]}),
            json!({"id":"c0","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":"naive"},"finish_reason":"stop"}]}),
        ]
    } else if idx == 1 {
        vec![
            json!({"id":"c1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"reasoning_content":"Need cert note too. [walk #6101]"},"finish_reason":null}]}),
        ]
    } else {
        vec![
            json!({"id":"c2","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":"final answer port 9443"},"finish_reason":"stop"}]}),
        ]
    };
    let mut payload = String::new();
    for ch in sse {
        payload.push_str(&format!("data: {ch}\n\n"));
    }
    payload.push_str("data: [DONE]\n\n");
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"))],
        Body::from(payload),
    )
        .into_response()
}

#[tokio::test]
async fn proxy_end_to_end_inner_voice_tier2_distilled_and_bracket_walk() {
    let t2_app = Router::new().route(
        "/completion",
        post(|| async {
            Json(json!({
                "content": "INJECT: I should probe port 9443 with X-Callosa-Trace: v2-strict instead of 8080.",
                "completion_probabilities": []
            }))
        }),
    );
    let t2_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let t2_url = format!("http://127.0.0.1:{}", t2_listener.local_addr().unwrap().port());
    let t2_srv = tokio::spawn(async move {
        axum::serve(t2_listener, t2_app).await.unwrap();
    });

    let loc_app = Router::new()
        .route(
            "/v1/brains",
            get(|| async {
                Json(json!({ "default_brain": "project", "brains": [{ "id": "project", "name": "Project", "stats": { "items": 2 }, "is_default": true }] }))
            }),
        )
        .route(
            "/v1/recall",
            post(|| async {
                Json(json!({
                    "warnings": [{
                        "id": 6101, "brain": "project", "region": "amygdala",
                        "title": "Staging proxy rejects port 8080 and missing X-Callosa-Trace header",
                        "content": "FIX: Always probe port 9443 with header `X-Callosa-Trace: v2-strict`.",
                        "trust_score": 1.0, "stage": "graduated", "score": 0.95
                    }],
                    "playbooks_and_rules": [], "memories": [], "beliefs": []
                }))
            }),
        )
        .route(
            "/v1/viewer/items",
            get(|| async {
                Json(json!({
                    "items": [
                        { "id": 6101, "region": "amygdala", "title": "Staging proxy port 9443", "content": "Use X-Callosa-Trace: v2-strict", "trust_score": 1.0, "stage": "graduated" },
                        { "id": 6102, "region": "basal_ganglia", "title": "TLS client cert rotation checklist", "content": "Rotate certs >72h before expiry", "trust_score": 0.95, "stage": "graduated" }
                    ]
                }))
            }),
        )
        .route(
            "/v1/viewer/edges",
            get(|| async { Json(json!({ "edges": [{ "src": 6101, "rel": "fixes", "dst": 6102 }] })) }),
        )
        .route("/v1/beliefs", get(|| async { Json(json!({ "triples": [] })) }))
        .route("/v1/telemetry/event", post(|| async { StatusCode::OK }));
    let loc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loc_url = format!("http://127.0.0.1:{}", loc_listener.local_addr().unwrap().port());
    let loc_srv = tokio::spawn(async move {
        axum::serve(loc_listener, loc_app).await.unwrap();
    });

    let up_st = MockProxyUpstream {
        calls: Arc::new(AtomicUsize::new(0)),
        bodies: Arc::new(Mutex::new(Vec::new())),
    };
    let up_app = Router::new()
        .route("/v1/chat/completions", post(mock_iv_upstream))
        .with_state(up_st.clone());
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    let up_url = format!("http://127.0.0.1:{up_port}/v1");
    let up_srv = tokio::spawn(async move {
        axum::serve(up_listener, up_app).await.unwrap();
    });

    let mut cfg = AppConfig::default();
    cfg.cognitive.injection_style = "inner_voice".to_string();
    cfg.cognitive.inner_voice_format = "conversational".to_string();
    cfg.cognitive.inner_voice_prompt_mode = "universal_gated".to_string();
    cfg.cognitive.echo_inner_voice_downstream = false;
    cfg.monitor.min_clause_tokens = 6;
    cfg.gate.cooldown_tokens = 0;
    cfg.thalamus.mode = "tier2".to_string();
    cfg.thalamus.tier2_server_url = t2_url;

    let tmp = tempfile::tempdir().unwrap();
    let state = AppState::new(cfg, tmp.path().join("state.json"), None);
    let mut models_index = BTreeMap::new();
    let srv_info = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock".to_string(),
        host: "127.0.0.1".to_string(),
        port: up_port,
        base_url: up_url,
        engine: "vLLM".to_string(),
        models: vec!["mock".to_string()],
        model_metadata: BTreeMap::new(),
        latency_ms: 1.0,
        is_local: true,
    };
    models_index.insert("mock".to_string(), srv_info.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv_info],
            models_index,
            locira: Some(DiscoveredLocira {
                url: loc_url,
                default_brain: "project".to_string(),
                brain_count: 1,
                total_items: 2,
                latency_ms: 1.0,
                is_local: true,
            }),
            locira_brains: vec![LociraBrain {
                id: "project".to_string(),
                name: "Project".to_string(),
                description: String::new(),
                item_count: 2,
                domain: String::new(),
                is_default: true,
            }],
            local_lan_ip: None,
            scanned_hosts: 1,
            scan_duration_ms: 1,
        })
        .await;

    let app = build_router(state);
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_url = format!("http://127.0.0.1:{}/v1/chat/completions", proxy_listener.local_addr().unwrap().port());
    let proxy_srv = tokio::spawn(async move {
        axum::serve(proxy_listener, app).await.unwrap();
    });

    let resp = reqwest::Client::new()
        .post(&proxy_url)
        .json(&json!({
            "model": "mock",
            "messages": [{ "role": "user", "content": "Check staging proxy /healthz endpoint." }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"].as_str(), Some("final answer port 9443"));

    let recorded = up_st.bodies.lock().unwrap();
    assert!(recorded.len() >= 3, "expected 3 upstream calls (inject + walk + final), got {}", recorded.len());
    let seg1_r = recorded[1]["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["reasoning_content"]
        .as_str()
        .unwrap();
    assert!(
        seg1_r.contains("I should probe port 9443 with X-Callosa-Trace: v2-strict instead of 8080."),
        "unexpected seg1_r: {seg1_r:?}"
    );
    assert!(
        seg1_r.contains("optional linked note: \"TLS client cert rotation checklist\""),
        "unexpected seg1_r: {seg1_r:?}"
    );

    let seg2_r = recorded[2]["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["reasoning_content"]
        .as_str()
        .unwrap();
    assert!(seg2_r.contains("(Recalling from memory"));
    assert!(seg2_r.contains("TLS client cert rotation checklist"));

    proxy_srv.abort();
    up_srv.abort();
    loc_srv.abort();
    t2_srv.abort();
}

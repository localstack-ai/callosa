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
    assert!(nt.thalamus.tier1_timeout_ms >= 250);
    assert!(AppConfig::default().thalamus.tier1_timeout_ms >= 250);

    let round_trip: AppConfig =
        serde_json::from_str(&serde_json::to_string(&nt).unwrap()).expect("round trip");
    assert_eq!(round_trip.thalamus.mode, "cascade");
    assert_eq!(
        round_trip.cognitive.inner_voice_prompt_mode,
        "universal_gated"
    );

    nt.apply_preset("focused_recall").expect("focused_recall preset exists");
    assert!((nt.gate.threshold_scale - 0.60).abs() < 1e-6);
    assert!((nt.thalamus.tier1_prefilter_ratio - 0.15).abs() < 1e-6);
    assert!((nt.thalamus.tier1_tau_inject - 0.35).abs() < 1e-6);
    assert_eq!(nt.thalamus.tier2_tau_inject, Some(0.30));
    assert_eq!(nt.cognitive.subconscious_top_k, 8);
    assert_eq!(nt.thalamus.tier1_top_k, 5);
    assert_eq!(nt.monitor.min_clause_tokens, 16);
    assert_eq!(nt.thalamus.mode, "cascade");

    nt.apply_preset("neural_thalamus").expect("switch back to neural_thalamus");
    assert!((nt.gate.threshold_scale - 0.86).abs() < 1e-6);
    assert!((nt.thalamus.tier1_prefilter_ratio - 0.35).abs() < 1e-6);
    assert!((nt.thalamus.tier1_tau_inject - 0.45).abs() < 1e-6);
    assert_eq!(nt.thalamus.tier2_tau_inject, Some(0.35));
    assert_eq!(nt.cognitive.subconscious_top_k, 6);
    assert_eq!(nt.thalamus.tier1_top_k, 3);
    assert_eq!(nt.monitor.min_clause_tokens, 24);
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

#[test]
fn tier1_score_candidates_with_budget_parity_and_early_exit() {
    let bundle = local_tier1_bundle();
    if !bundle.exists() {
        eprintln!(
            "Skipping budget parity ONNX test: bundle not present at {}",
            bundle.display()
        );
        return;
    }
    let scorer =
        Tier1OnnxScorer::load(&bundle, 4, Some(0.35), Some(0.65)).expect("load tier1 zip");

    let mk = |id: i64, brain: &str, region: &str, title: &str, content: &str, ratio: f64| {
        let mut c = Candidate::new(
            MemoryItem {
                id,
                brain: brain.to_string(),
                region: region.to_string(),
                title: title.to_string(),
                content: content.to_string(),
                trust_score: 0.9,
                stage: "graduated".to_string(),
                supersedes_id: None,
                valid_from: None,
                valid_until: None,
                anchor_changed: false,
                tags: vec![],
            },
            0.85,
        );
        c.normalized_ratio = ratio;
        c
    };

    let cands = vec![
        mk(
            1,
            "coding-core-v1",
            "neocortex",
            "RF antenna tuning capacitor token",
            "Adjust the trim capacitor on the 20m ham radio antenna matching network.",
            0.95,
        ),
        mk(
            2,
            "coding-core-v1",
            "amygdala",
            "Python 3.10 fromisoformat rejects trailing Z",
            "TRIGGER: datetime.fromisoformat on ISO UTC timestamps. FAILURE: ValueError on Python <3.11 for 'Z'. FIX: Replace trailing 'Z' with '+00:00' first.",
            0.90,
        ),
        mk(
            3,
            "finance",
            "neocortex",
            "Roth IRA contribution limits",
            "Annual contribution limits change yearly based on IRS inflation adjustments.",
            0.80,
        ),
    ];

    let goal = "Parse ISO UTC timestamps in Python 3.10";
    let clause = "Calling datetime.fromisoformat('2026-01-01T00:00:00Z') raises ValueError.";

    let t0 = std::time::Instant::now();
    let full = scorer
        .score_candidates_with_budget(goal, clause, &cands, 3, None)
        .expect("budget score");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!full.is_empty());
    assert!(
        elapsed_ms < 250.0,
        "expected score_candidates_with_budget < 250ms, got {elapsed_ms:.1}ms"
    );

    // Exact parity vs single-item score_one.
    for s in &full {
        let single = scorer
            .score_one(goal, clause, &s.candidate)
            .expect("single score");
        for i in 0..3 {
            assert!(
                (s.action_probs[i] - single.action_probs[i]).abs() < 1e-6,
                "prob mismatch for id {}: {:?} vs {:?}",
                s.candidate.item.id,
                s.action_probs,
                single.action_probs
            );
        }
        assert!((s.loop_prob - single.loop_prob).abs() < 1e-6);
    }

    // Already-elapsed soft deadline returns partial result (first candidate) instead of failing.
    let expired = std::time::Instant::now();
    let partial = scorer
        .score_candidates_with_budget(goal, clause, &cands, 3, Some(expired))
        .expect("partial budget score");
    assert_eq!(partial.len(), 1);
    assert_eq!(partial[0].candidate.item.id, 1);
}

#[test]
fn multi_brain_router_domains_core_sticky_and_word_boundaries() {
    use callosa::locira::select_brains_for_recall;

    let mk = |id: &str, name: &str, description: &str, is_default: bool, item_count: usize| {
        LociraBrain {
            id: id.to_string(),
            name: name.to_string(),
            description: description.to_string(),
            is_default,
            item_count,
            domain: String::new(),
        }
    };

    let catalog = vec![
        mk("core", "Personal", "Default shared permanent brain + registered project brains", true, 1030),
        mk("finance", "Finance (Private)", "Isolated private brain for finance", false, 4),
        mk("health", "Health (Private)", "Isolated private brain for health", false, 43),
        mk("coding-core-v1", "Coding", "Distilled Coding & Debugging Brain", false, 12861),
        mk("cad-cadquery-v1", "Cadquery", "CAD, CadQuery, OpenCASCADE (OCCT) Topology & STEP/STL Export Brain", false, 2426),
        mk("machining-toolmaker-v1", "Machining", "CNC Machining, G-Code Multi-Dialect, Carbide Grades (ISO 513) & Toolmaking Brain", false, 1643),
        mk("electronics-diy-v1", "Electronics", "Arduino, ESP32, Raspberry Pi, KiCad & Embedded DIY Electronics Brain", false, 5582),
        mk("chemistry-core-v1", "Chemistry", "Chemistry Safety, Stoichiometry, Molecular Representations & Lab Synthesis Brain", false, 7530),
        mk("frontend-ui-v1", "Frontend UI", "HTML, CSS, Tailwind v4, Design Systems (Apple / DJI / Material 3) & Accessibility Brain", false, 1432),
        mk("dfm-3dprint-v1", "Additive Manufacturing", "3D Printing (FDM/SLA/SLS) & Design for Manufacturing (CNC/Injection Molding) Brain", false, 494),
        mk("ham-rf-antenna-v1", "Ham Radio", "Amateur Radio, RF Engineering, NEC-2 Antenna Modeling & FCC Part 97 Brain", false, 1688),
        mk("natural-medicine", "Natural Medicine", "Standalone Natural Medicine research & clinical evidence brain", false, 1048),
        mk("food", "Food — Dietitian & Chef", "Standalone culinary techniques, recipes, nutrition science & meal prep brain", false, 3801),
        mk("emergent-spacetime-quantum", "Emergent Spacetime & Quantum", "Standalone holographic cosmology & quantum entanglement brain", false, 922),
        mk("stochastic-calculus", "Stochastic Calculus", "Standalone Itô/Stratonovich, singular limits & SDE schemes brain", false, 658),
    ];
    let mounted: Vec<String> = catalog.iter().map(|b| b.id.clone()).collect();

    // 1. Low WBC / natural medicine query.
    let wbc = select_brains_for_recall(
        "What natural approaches or herbs like astragalus help support a low white blood cell count?",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(wbc.contains(&"core".to_string()), "wbc={wbc:?}");
    assert!(wbc.contains(&"health".to_string()), "wbc={wbc:?}");
    assert!(wbc.contains(&"natural-medicine".to_string()), "wbc={wbc:?}");
    assert!(!wbc.contains(&"coding-core-v1".to_string()), "wbc={wbc:?}");
    assert!(!wbc.contains(&"finance".to_string()), "wbc={wbc:?}");
    assert!(!wbc.contains(&"machining-toolmaker-v1".to_string()), "wbc={wbc:?}");

    // 2. CNC G43/G49 tool change query.
    let cnc = select_brains_for_recall(
        "Give me a safe Fanuc CNC tool change routine with G43/G49 offsets and G53 Z0 retract.",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(cnc.contains(&"core".to_string()), "cnc={cnc:?}");
    assert!(cnc.contains(&"machining-toolmaker-v1".to_string()), "cnc={cnc:?}");
    assert!(!cnc.contains(&"food".to_string()), "cnc={cnc:?}");
    assert!(!cnc.contains(&"health".to_string()), "cnc={cnc:?}");

    // 3. Steak / sous vide chicken query.
    let food = select_brains_for_recall(
        "I'm reverse-searing a ribeye steak and cooking chicken breast sous vide.",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(food.contains(&"core".to_string()), "food={food:?}");
    assert!(food.contains(&"food".to_string()), "food={food:?}");

    // 4. Python asyncio event loop deadlock query.
    let py = select_brains_for_recall(
        "In Python, why does initializing an asyncio event loop deadlock?",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(py.contains(&"core".to_string()), "py={py:?}");
    assert!(py.contains(&"coding-core-v1".to_string()), "py={py:?}");

    // 5. Open-ended personal history query.
    let personal = select_brains_for_recall(
        "What did I work on recently?",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(personal.contains(&"core".to_string()), "personal={personal:?}");
    assert!(personal.len() <= 4, "personal={personal:?}");

    // 6. Ham radio 20m dipole SWR query.
    let rf = select_brains_for_recall(
        "Tuning a 20m dipole antenna for low SWR with a balun",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(rf.contains(&"core".to_string()), "rf={rf:?}");
    assert!(rf.contains(&"ham-rf-antenna-v1".to_string()), "rf={rf:?}");

    // 7. Word-boundary check: "performance monitor" must NOT falsely match rf or ito.
    let wb = select_brains_for_recall(
        "Check the performance monitor readout",
        &mounted,
        &catalog,
        &[],
        4,
    );
    assert!(!wb.contains(&"ham-rf-antenna-v1".to_string()), "wb={wb:?}");
    assert!(!wb.contains(&"stochastic-calculus".to_string()), "wb={wb:?}");

    // 8. Sticky brain check on vague follow-up clause.
    let sticky = select_brains_for_recall(
        "let me check the exact numbers",
        &mounted,
        &catalog,
        &["natural-medicine".to_string()],
        4,
    );
    assert!(sticky.contains(&"core".to_string()), "sticky={sticky:?}");
    assert!(
        sticky.contains(&"natural-medicine".to_string()),
        "sticky={sticky:?}"
    );

    // 9. Small mount list (<= 4) returns all mounted brains unchanged.
    let small = vec!["core".to_string(), "food".to_string(), "health".to_string()];
    let out_small = select_brains_for_recall("anything at all", &small, &catalog, &[], 4);
    assert_eq!(out_small, small);
}

#[test]
fn find_latest_inline_verb_ignores_negated_and_deliberative_mentions() {
    let ignored = [
        "Do not emit [walk #1657].",
        "Should I emit [walk #2290]",
        "I should emit [walk #1628]?",
        "This looks unrelated, so ignore [walk #2242]",
        "Linked fix — emit [walk #2290] only if relevant",
        "don't call [walk #5]",
        "Avoid calling [walk #42] here",
        "Whether to emit [walk #882] is unclear",
    ];
    for s in ignored {
        assert!(
            find_latest_inline_verb(s).is_none(),
            "expected None for negated/deliberative mention: {s:?}"
        );
    }

    let valid = [
        ("Checking linked note [walk #412] now", "[walk #412]"),
        ("This note is relevant, so emit [walk #25]", "[walk #25]"),
        ("I should emit [walk #5]", "[walk #5]"),
        ("Emit `[walk #25]` now", "[walk #25]"),
    ];
    for (s, expected) in valid {
        let found = find_latest_inline_verb(s).map(|(_, _, raw)| raw);
        assert_eq!(found.as_deref(), Some(expected), "input={s:?}");
    }
}

#[tokio::test]
async fn proxy_thalamus_dedups_below_tau_and_enforces_interrupt_budget() {
    let t2_calls = Arc::new(AtomicUsize::new(0));
    let t2_calls_ref = t2_calls.clone();
    let t2_app = Router::new().route(
        "/completion",
        post(move || {
            let cnt = t2_calls_ref.clone();
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                Json(json!({
                    "content": "INJECT: Double-check FDM horizontal hole clearance (use +0.20mm radial).",
                    "completion_probabilities": []
                }))
            }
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
                Json(json!({
                    "default_brain": "dfm-3dprint-v1",
                    "brains": [{ "id": "dfm-3dprint-v1", "name": "DFM", "stats": { "items": 2 }, "is_default": true }]
                }))
            }),
        )
        .route(
            "/v1/recall",
            post(|| async {
                // score=0.50 -> below heuristic tau (0.76 * 1.0 = 0.76, ratio ~0.66 < 1.0),
                // but above tier1_prefilter_ratio (0.35), so ONLY Thalamus Tier 2 fires it.
                Json(json!({
                    "warnings": [],
                    "playbooks_and_rules": [
                        {
                            "id": 5, "brain": "dfm-3dprint-v1", "region": "pfc",
                            "title": "Vertical vs horizontal hole tolerance asymmetry in FDM",
                            "content": "Add +0.20 mm radial clearance to horizontal holes.",
                            "trust_score": 1.0, "stage": "graduated", "score": 0.45
                        },
                        {
                            "id": 6, "brain": "dfm-3dprint-v1", "region": "pfc",
                            "title": "Minimum wall thickness for FDM brackets",
                            "content": "Keep structural walls at least 3 mm thick.",
                            "trust_score": 1.0, "stage": "graduated", "score": 0.42
                        }
                    ],
                    "memories": [],
                    "beliefs": []
                }))
            }),
        )
        .route(
            "/v1/viewer/items",
            get(|| async { Json(json!({ "items": [] })) }),
        )
        .route(
            "/v1/viewer/edges",
            get(|| async { Json(json!({ "edges": [] })) }),
        )
        .route("/v1/beliefs", get(|| async { Json(json!({ "triples": [] })) }))
        .route("/v1/telemetry/event", post(|| async { StatusCode::OK }));
    let loc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loc_url = format!("http://127.0.0.1:{}", loc_listener.local_addr().unwrap().port());
    let loc_srv = tokio::spawn(async move {
        axum::serve(loc_listener, loc_app).await.unwrap();
    });

    let up_calls = Arc::new(AtomicUsize::new(0));
    let up_calls_ref = up_calls.clone();
    let up_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let calls = up_calls_ref.clone();
            async move {
                let idx = calls.fetch_add(1, Ordering::SeqCst);
                let sse = if idx == 0 {
                    vec![
                        json!({"id":"d0","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"reasoning_content":"First clause about printing horizontal M6 holes in the wall bracket now. "},"finish_reason":null}]}),
                        json!({"id":"d0","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":"naive"},"finish_reason":"stop"}]}),
                    ]
                } else {
                    vec![
                        json!({"id":"d1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"reasoning_content":"Second clause about printing horizontal M6 holes again in the bracket now. "},"finish_reason":null}]}),
                        json!({"id":"d1","object":"chat.completion.chunk","created":1,"model":"mock","choices":[{"index":0,"delta":{"content":"done"},"finish_reason":"stop"}]}),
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
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_port = up_listener.local_addr().unwrap().port();
    let up_srv = tokio::spawn(async move {
        axum::serve(up_listener, up_app).await.unwrap();
    });

    let mut cfg = AppConfig::default();
    cfg.cognitive.injection_style = "inner_voice".to_string();
    cfg.cognitive.enable_conscious_verbs = false;
    cfg.monitor.min_clause_tokens = 6;
    cfg.gate.cooldown_tokens = 0;
    cfg.gate.max_subconscious_interrupts = 1;
    cfg.thalamus.mode = "tier2".to_string();
    cfg.thalamus.tier2_server_url = t2_url;
    cfg.thalamus.tier1_prefilter_ratio = 0.35;
    cfg.selection.default_model = Some("mock".to_string());
    cfg.selection.mounted_brains = vec!["dfm-3dprint-v1".to_string()];

    let tmp = tempfile::tempdir().unwrap();
    let state = AppState::new(cfg, tmp.path().join("state.json"), None);
    let srv_info = DiscoveredServer {
        id: format!("127.0.0.1:{up_port}"),
        label: "Mock".to_string(),
        host: "127.0.0.1".to_string(),
        port: up_port,
        base_url: format!("http://127.0.0.1:{up_port}/v1"),
        engine: "vLLM".to_string(),
        models: vec!["mock".to_string()],
        model_metadata: BTreeMap::new(),
        latency_ms: 1.0,
        is_local: true,
    };
    let mut models_index = BTreeMap::new();
    models_index.insert("mock".to_string(), srv_info.clone());
    state
        .set_discovery_snapshot(DiscoveryResult {
            servers: vec![srv_info],
            models_index,
            locira: Some(DiscoveredLocira {
                url: loc_url,
                default_brain: "dfm-3dprint-v1".to_string(),
                brain_count: 1,
                total_items: 2,
                latency_ms: 1.0,
                is_local: true,
            }),
            locira_brains: vec![LociraBrain {
                id: "dfm-3dprint-v1".to_string(),
                name: "DFM".to_string(),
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

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let router = build_router(state.clone());
    let proxy_srv = tokio::spawn(async move {
        axum::serve(proxy_listener, router).await.unwrap();
    });

    let client = reqwest::Client::new();
    let resp: Value = client
        .post(format!("http://127.0.0.1:{proxy_port}/v1/chat/completions"))
        .json(&json!({
            "model": "mock",
            "stream": false,
            "messages": [{ "role": "user", "content": "Design FDM wall bracket holes" }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(resp["choices"][0]["message"]["content"], "done");
    let status = state.status_payload().await;
    let intuitions: Vec<_> = status
        .recent_activity
        .iter()
        .filter(|e| e.kind == "intuition")
        .collect();
    assert_eq!(
        intuitions.len(),
        1,
        "expected exactly 1 Thalamus intuition under budget=1, got {:?}",
        intuitions
    );
    assert_eq!(
        t2_calls.load(Ordering::SeqCst),
        1,
        "Tier 2 must not be invoked again after budget is exhausted"
    );

    t2_srv.abort();
    loc_srv.abort();
    up_srv.abort();
    proxy_srv.abort();
}

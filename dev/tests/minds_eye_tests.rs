use axum::{routing::post, Json, Router};
use callosa::cognitive::verbs::parse_verb_tag;
use callosa::config::AppConfig;
use callosa::minds_eye::{is_minds_eye_verb, MindsEyeClient};
use serde_json::{json, Value};
use tokio::net::TcpListener;

#[test]
fn minds_eye_config_defaults_and_normalize() {
    let mut cfg = AppConfig::default();
    assert!(!cfg.minds_eye.enabled);
    assert_eq!(cfg.minds_eye.url, "http://127.0.0.1:8777");
    assert_eq!(cfg.minds_eye.timeout_ms, 350);
    assert!(cfg.minds_eye.inject_on_verified);
    assert_eq!(cfg.minds_eye.max_injections_per_turn, 2);

    cfg.minds_eye.url = "  http://127.0.0.1:8777///  ".to_string();
    cfg.minds_eye.timeout_ms = 99_999;
    cfg.minds_eye.max_injections_per_turn = 42;
    cfg.normalize();
    assert_eq!(cfg.minds_eye.url, "http://127.0.0.1:8777");
    assert_eq!(cfg.minds_eye.timeout_ms, 3000);
    assert_eq!(cfg.minds_eye.max_injections_per_turn, 6);

    cfg.minds_eye.url = "   ".to_string();
    cfg.minds_eye.timeout_ms = 1;
    cfg.normalize();
    assert_eq!(cfg.minds_eye.url, "http://127.0.0.1:8777");
    assert_eq!(cfg.minds_eye.timeout_ms, 50);
}

#[test]
fn parses_minds_eye_bracket_and_xml_verbs() {
    for (raw, expected_op) in [
        (r#"[compile "wet steak on hot skillet"]"#, "compile"),
        (r#"[deduce "coaxial shafts with clutch"]"#, "deduce"),
        (r#"[check_model "automatic transmission"]"#, "check_model"),
        (r#"[dream "cool battery pack"]"#, "dream"),
        (r#"<brain op="compile" query="wet steak" />"#, "compile"),
        (r#"<brain op="deduce" query="planetary gear" />"#, "deduce"),
    ] {
        let v = parse_verb_tag(raw).unwrap_or_else(|| panic!("failed to parse {raw}"));
        assert_eq!(v.op, expected_op);
        assert!(is_minds_eye_verb(&v.op));
        assert!(v.attrs.get("query").map(|s| !s.is_empty()).unwrap_or(false));
    }
    assert!(!is_minds_eye_verb("recall"));
    assert!(!is_minds_eye_verb("walk"));
}

#[tokio::test]
async fn minds_eye_client_handles_unreachable_port_gracefully() {
    let client = MindsEyeClient::new(reqwest::Client::new(), "http://127.0.0.1:19", 100);
    let res = client
        .post_thought("drop a wet steak onto a hot skillet", "cook steak", 1)
        .await;
    assert!(res.is_none());
}

#[tokio::test]
async fn minds_eye_client_parses_mock_thought_and_verb_responses() {
    let app = Router::new()
        .route(
            "/v3/session/thought",
            post(|Json(_body): Json<Value>| async {
                Json(json!({
                    "step": 1,
                    "thalamus": { "fire": true, "rho": 1.42 },
                    "active_kind": "bond_graph",
                    "inner_voice": "Wait — mentally simulating that setup shows a physical fault: 100 C steam clamp.",
                    "compiled": {
                        "matched_domain": "culinary_thermal",
                        "matched_scenario": "steak_wet",
                        "fault_detected": true,
                        "fault_codes": ["PHASE_CLAMP_PINNED"],
                        "intuition_block": "<intuition>100 C steam clamp</intuition>"
                    }
                }))
            }),
        )
        .route(
            "/v3/verb",
            post(|Json(_body): Json<Value>| async {
                Json(json!({
                    "op": "compile",
                    "inner_voice": "Compiled wet steak: PHASE_CLAMP_PINNED"
                }))
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = MindsEyeClient::new(reqwest::Client::new(), format!("http://{addr}"), 500);
    let out = client
        .post_thought("wet steak", "sear steak", 1)
        .await
        .expect("expected MindsEyeThoughtOutcome");
    assert!(out.fire);
    assert!(out.fault_detected);
    assert_eq!(out.domain, "culinary_thermal");
    assert_eq!(out.scenario, "steak_wet");
    assert_eq!(out.active_kind, "bond_graph");
    assert_eq!(out.fault_codes, vec!["PHASE_CLAMP_PINNED"]);
    assert!(out.inner_voice.contains("100 C steam clamp"));

    let vout = client
        .execute_verb(r#"[compile "wet steak"]"#)
        .await
        .expect("expected MindsEyeVerbOutcome");
    assert_eq!(vout.op, "compile");
    assert!(vout.inner_voice.contains("PHASE_CLAMP_PINNED"));

    srv.abort();
}

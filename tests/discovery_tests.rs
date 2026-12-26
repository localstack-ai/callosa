use axum::routing::get;
use axum::{Json, Router};
use callosa::api::build_router;
use callosa::config::AppConfig;
use callosa::discovery::{
    normalize_v1_base, probe_llm_server, probe_locira_server, DiscoveryResult,
};
use callosa::state::AppState;
use serde_json::json;
use std::time::Duration;
use tokio::net::TcpListener;

async fn spawn_mock_server(router: Router) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    port
}

#[tokio::test]
async fn discovers_openai_ollama_and_locira_servers_and_routes_models() {
    let openai_app = Router::new().route(
        "/v1/models",
        get(|| async {
            Json(json!({
                "object": "list",
                "data": [
                    {
                        "id": "qwen3-32b-instruct",
                        "owned_by": "switchgear",
                        "max_model_len": 200000,
                        "context_length": 200000,
                        "capabilities": ["vision"]
                    },
                    { "id": "deepseek-r1-distill" }
                ]
            }))
        }),
    );
    let openai_port = spawn_mock_server(openai_app).await;

    let ollama_app = Router::new().route(
        "/api/tags",
        get(|| async {
            Json(json!({
                "models": [
                    { "name": "llama3.3:70b" }
                ]
            }))
        }),
    );
    let ollama_port = spawn_mock_server(ollama_app).await;

    let locira_app = Router::new().route(
        "/v1/brains",
        get(|| async {
            Json(json!({
                "default_brain": "core",
                "brains": [
                    { "id": "core", "name": "Core Brain", "stats": { "items": 42 }, "is_default": true },
                    { "id": "coding", "name": "Coding Brain", "stats": { "items": 120 } }
                ]
            }))
        }),
    );
    let locira_port = spawn_mock_server(locira_app).await;

    let client = reqwest::Client::new();
    let srv_openai = probe_llm_server(
        &client,
        &format!("http://127.0.0.1:{openai_port}"),
        "",
        Duration::from_secs(2),
        None,
    )
    .await
    .expect("OpenAI server should be discovered");
    assert_eq!(srv_openai.models.len(), 2);
    assert_eq!(
        normalize_v1_base(&format!("http://127.0.0.1:{openai_port}/chat/completions")),
        format!("http://127.0.0.1:{openai_port}/v1")
    );

    let srv_ollama = probe_llm_server(
        &client,
        &format!("http://127.0.0.1:{ollama_port}/v1"),
        "",
        Duration::from_secs(2),
        None,
    )
    .await
    .expect("Ollama /api/tags fallback should discover model");
    assert_eq!(srv_ollama.engine, "Ollama");
    assert_eq!(srv_ollama.models, vec!["llama3.3:70b"]);

    let (locira_info, brains) = probe_locira_server(
        &client,
        &format!("http://127.0.0.1:{locira_port}"),
        Duration::from_secs(2),
        None,
    )
    .await
    .expect("Locira server should be discovered");
    assert_eq!(locira_info.brain_count, 2);
    assert_eq!(locira_info.total_items, 162);
    assert_eq!(brains.len(), 2);

    // Verify AppState multi-model routing + default fallback
    let tmp_cfg = std::env::temp_dir().join(format!("callosa_next_disc_{}.json", uuid::Uuid::new_v4()));
    let state = AppState::new(AppConfig::default(), tmp_cfg.clone(), None);
    let mut disc = DiscoveryResult::default();
    for m in &srv_openai.models {
        disc.models_index.insert(m.clone(), srv_openai.clone());
    }
    for m in &srv_ollama.models {
        disc.models_index.insert(m.clone(), srv_ollama.clone());
    }
    disc.servers = vec![srv_openai.clone(), srv_ollama.clone()];
    disc.locira = Some(locira_info);
    disc.locira_brains = brains;
    state.set_discovery_snapshot(disc).await;

    let (routed_srv, routed_model) = state.resolve_upstream("llama3.3:70b").await.unwrap();
    assert_eq!(routed_srv.port, ollama_port);
    assert_eq!(routed_model, "llama3.3:70b");

    let (fallback_srv, fallback_model) = state.resolve_upstream("local").await.unwrap();
    assert_eq!(fallback_srv.port, openai_port);
    assert_eq!(fallback_model, "qwen3-32b-instruct");

    // Verify /v1/models preserves upstream context_length, max_model_len, capabilities
    let proxy_port = spawn_mock_server(build_router(state)).await;
    let listed: serde_json::Value = client
        .get(format!("http://127.0.0.1:{proxy_port}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let qwen_entry = listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "qwen3-32b-instruct")
        .unwrap();
    assert_eq!(qwen_entry["context_length"], 200000);
    assert_eq!(qwen_entry["max_model_len"], 200000);
    assert_eq!(qwen_entry["capabilities"][0], "vision");

    let _ = std::fs::remove_file(tmp_cfg);
}

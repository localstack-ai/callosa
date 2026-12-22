use crate::config::AppConfig;
use crate::proxy::{
    handle_chat_completions, handle_list_models, handle_passthrough_completions,
    handle_passthrough_embeddings,
};
use crate::state::{ActivityEvent, AppState};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::Stream;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;
use tower_http::cors::CorsLayer;

const INDEX_HTML: &str = include_str!("ui/index.html");
const STYLES_CSS: &str = include_str!("ui/styles.css");
const APP_JS: &str = include_str!("ui/app.js");
const STUDIO_INDEX_HTML: &str = include_str!("ui-studio/index.html");
const STUDIO_STYLES_CSS: &str = include_str!("ui-studio/styles.css");
const STUDIO_APP_JS: &str = include_str!("ui-studio/app.js");
const LOGO_PNG: &[u8] = include_bytes!("../assets/logo.png");

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/styles.css", get(serve_css))
        .route("/app.js", get(serve_js))
        .route("/studio", get(serve_studio_index))
        .route("/studio/", get(serve_studio_index))
        .route("/studio/styles.css", get(serve_studio_css))
        .route("/studio/app.js", get(serve_studio_js))
        .route("/logo.png", get(serve_logo))
        .route("/api/status", get(api_status))
        .route("/api/rescan", post(api_rescan))
        .route("/api/default-model", post(api_default_model))
        .route("/api/brains", post(api_brains))
        .route("/api/toggle", post(api_toggle))
        .route("/api/preset", post(api_preset))
        .route("/api/test", post(api_test_connection))
        .route("/api/settings", get(api_get_settings).put(api_put_settings))
        .route("/api/settings/reset", post(api_reset_settings))
        .route("/api/events", get(api_events))
        .route("/api/trainer/status", get(api_trainer_status))
        .route("/api/trainer/*rest", get(api_trainer_get).post(api_trainer_post))
        .route("/trainer/report", get(api_trainer_report))
        .route("/trainer/dialin", get(api_trainer_dialin))
        .route("/v1/models", get(handle_list_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_passthrough_completions))
        .route("/v1/embeddings", post(handle_passthrough_embeddings))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_index() -> Response {
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"))],
        INDEX_HTML,
    )
        .into_response()
}

async fn serve_css() -> Response {
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/css; charset=utf-8"))],
        STYLES_CSS,
    )
        .into_response()
}

async fn serve_js() -> Response {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/javascript; charset=utf-8"),
        )],
        APP_JS,
    )
        .into_response()
}

async fn serve_studio_index() -> Response {
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"))],
        STUDIO_INDEX_HTML,
    )
        .into_response()
}

async fn serve_studio_css() -> Response {
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static("text/css; charset=utf-8"))],
        STUDIO_STYLES_CSS,
    )
        .into_response()
}

async fn serve_studio_js() -> Response {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/javascript; charset=utf-8"),
        )],
        STUDIO_APP_JS,
    )
        .into_response()
}

async fn serve_logo() -> Response {
    (
        [(header::CONTENT_TYPE, HeaderValue::from_static("image/png"))],
        LOGO_PNG,
    )
        .into_response()
}

async fn api_status(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.status_payload().await)
}

async fn api_rescan(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.run_rescan().await)
}

#[derive(Deserialize)]
struct DefaultModelReq {
    model: String,
}

async fn api_default_model(
    State(state): State<AppState>,
    Json(body): Json<DefaultModelReq>,
) -> Response {
    let model = body.model.trim().to_string();
    if model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Model ID cannot be empty" })),
        )
            .into_response();
    }
    {
        let mut cfg = state.inner.config.write().await;
        cfg.selection.default_model = Some(model.clone());
    }
    if let Err(e) = state.save_config().await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response();
    }
    state
        .emit_activity(ActivityEvent::now(
            "config",
            "system",
            &model,
            format!("Default model set to {model}"),
            json!({}),
        ))
        .await;
    Json(state.status_payload().await).into_response()
}

#[derive(Deserialize)]
struct BrainsReq {
    brains: Vec<String>,
}

async fn api_brains(State(state): State<AppState>, Json(body): Json<BrainsReq>) -> Response {
    let mut cleaned: Vec<String> = Vec::new();
    for raw in body.brains {
        let b = raw.trim().to_string();
        if !b.is_empty() && !cleaned.iter().any(|x| x == &b) {
            cleaned.push(b);
        }
    }
    {
        let mut user_set = state.inner.brains_user_set.write().await;
        *user_set = true;
    }
    {
        let mut cfg = state.inner.config.write().await;
        cfg.selection.mounted_brains = cleaned.clone();
    }
    if let Err(e) = state.save_config().await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response();
    }
    state
        .emit_activity(ActivityEvent::now(
            "config",
            "system",
            "",
            format!("Mounted Locira brains: {}", if cleaned.is_empty() { "none".to_string() } else { cleaned.join(", ") }),
            json!({ "brains": cleaned }),
        ))
        .await;
    Json(state.status_payload().await).into_response()
}

#[derive(Deserialize)]
struct ToggleReq {
    enabled: bool,
}

async fn api_toggle(State(state): State<AppState>, Json(body): Json<ToggleReq>) -> Response {
    {
        let mut cfg = state.inner.config.write().await;
        cfg.cognitive.enabled = body.enabled;
    }
    if let Err(e) = state.save_config().await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response();
    }
    state
        .emit_activity(ActivityEvent::now(
            "config",
            "system",
            "",
            if body.enabled {
                "Cognitive Memory enabled"
            } else {
                "Switched to Pass-through mode"
            },
            json!({ "enabled": body.enabled }),
        ))
        .await;
    Json(state.status_payload().await).into_response()
}

#[derive(Deserialize)]
struct PresetReq {
    preset: String,
}

async fn api_preset(State(state): State<AppState>, Json(body): Json<PresetReq>) -> Response {
    {
        let mut cfg = state.inner.config.write().await;
        if let Err(e) = cfg.apply_preset(&body.preset) {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response();
        }
    }
    if let Err(e) = state.save_config().await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response();
    }
    state
        .emit_activity(ActivityEvent::now(
            "config",
            "system",
            "",
            format!("Applied '{}' tuning preset", body.preset),
            json!({ "preset": body.preset }),
        ))
        .await;
    Json(state.status_payload().await).into_response()
}

async fn api_test_connection(State(state): State<AppState>) -> impl IntoResponse {
    let Some((srv, model)) = state.effective_default_model().await else {
        return Json(json!({
            "ok": false,
            "error": "No LLM servers discovered yet. Start an inference server and click Rescan."
        }));
    };

    let cfg = state.inner.config.read().await.clone();
    let url = format!("{}/chat/completions", srv.base_url.trim_end_matches('/'));
    let payload = json!({
        "model": model,
        "messages": [
            { "role": "user", "content": "Reply with OK and nothing else." }
        ],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": false
    });

    let t0 = Instant::now();
    let mut req = state
        .inner
        .http_client
        .post(&url)
        .timeout(Duration::from_secs(20))
        .json(&payload);
    if !cfg.network.upstream_api_key.trim().is_empty() {
        req = req.bearer_auth(cfg.network.upstream_api_key.trim());
    }

    match req.send().await {
        Ok(resp) => {
            let latency_ms = (t0.elapsed().as_secs_f64() * 1000.0).round();
            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                return Json(json!({
                    "ok": false,
                    "model": model,
                    "server": srv.base_url,
                    "latency_ms": latency_ms,
                    "error": format!("HTTP {status}: {}", txt.chars().take(180).collect::<String>())
                }));
            }
            let data = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
            let reply = data["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("(empty reply)")
                .trim()
                .chars()
                .take(160)
                .collect::<String>();
            Json(json!({
                "ok": true,
                "model": model,
                "server": srv.base_url,
                "latency_ms": latency_ms,
                "reply_preview": reply
            }))
        }
        Err(e) => Json(json!({
            "ok": false,
            "model": model,
            "server": srv.base_url,
            "error": format!("Connection error: {e}")
        })),
    }
}

async fn api_get_settings(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.inner.config.read().await.clone();
    Json(cfg)
}

async fn apply_new_settings(state: &AppState, mut new_cfg: AppConfig) -> Response {
    new_cfg.normalize();
    if let Err(e) = new_cfg.validate() {
        return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response();
    }

    let (cur_host, cur_port) = state.inner.active_bind.read().await.clone();
    let bind_changed = cur_host != new_cfg.server.host || cur_port != new_cfg.server.port;

    let mut new_listener: Option<TcpListener> = None;
    if bind_changed {
        let addr = format!("{}:{}", new_cfg.server.host, new_cfg.server.port);
        match TcpListener::bind(&addr).await {
            Ok(listener) => {
                new_listener = Some(listener);
            }
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("Cannot bind to {addr}: {e}") })),
                )
                    .into_response();
            }
        }
    }

    let new_host = new_cfg.server.host.clone();
    let new_port = new_cfg.server.port;
    let (should_rescan, brains_changed) = {
        let prev = state.inner.config.read().await;
        let rescan = prev.network.enable_lan_scan != new_cfg.network.enable_lan_scan
            || prev.network.scan_ports != new_cfg.network.scan_ports
            || prev.network.locira_port != new_cfg.network.locira_port
            || prev.network.manual_llm_urls != new_cfg.network.manual_llm_urls
            || prev.network.locira_url_override != new_cfg.network.locira_url_override;
        let brains = prev.selection.mounted_brains != new_cfg.selection.mounted_brains;
        (rescan, brains)
    };
    if brains_changed {
        let mut user_set = state.inner.brains_user_set.write().await;
        *user_set = true;
    }

    {
        let mut cfg = state.inner.config.write().await;
        *cfg = new_cfg;
    }
    if let Err(e) = state.save_config().await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response();
    }

    if let Some(listener) = new_listener {
        {
            let mut active = state.inner.active_bind.write().await;
            *active = (new_host.clone(), new_port);
        }
        if let Some(tx) = state.inner.rebind_tx.read().await.clone() {
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(120)).await;
                let _ = tx.send(listener).await;
            });
        }
    }

    if should_rescan {
        state.run_rescan().await;
    }

    let status = state.status_payload().await;
    let redirect_url = if bind_changed {
        Some(format!("http://127.0.0.1:{new_port}"))
    } else {
        None
    };

    Json(json!({
        "ok": true,
        "rebound": bind_changed,
        "redirect_url": redirect_url,
        "status": status
    }))
    .into_response()
}

async fn api_put_settings(
    State(state): State<AppState>,
    Json(new_cfg): Json<AppConfig>,
) -> Response {
    apply_new_settings(&state, new_cfg).await
}

async fn api_reset_settings(State(state): State<AppState>) -> Response {
    let mut def = AppConfig::default();
    let cur_sel = state.inner.config.read().await.selection.clone();
    def.selection = cur_sel;
    apply_new_settings(&state, def).await
}

async fn api_events(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.inner.events_tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|res| match res {
        Ok(evt) => {
            let data = serde_json::to_string(&evt).unwrap_or_else(|_| "{}".to_string());
            Some(Ok(Event::default().data(data)))
        }
        Err(_) => None,
    });
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn trainer_base_url() -> String {
    std::env::var("CALLOSA_TRAINER_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:8795".to_string())
}

async fn api_trainer_status(State(state): State<AppState>) -> Response {
    let base = trainer_base_url();
    let url = format!("{base}/api/status");
    match state
        .inner
        .http_client
        .get(&url)
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(val) => Json(val).into_response(),
            Err(e) => Json(json!({
                "online": false,
                "url": base,
                "start_cmd": "./brain_trainer/run.sh",
                "error": format!("Invalid JSON: {e}")
            }))
            .into_response(),
        },
        Ok(resp) => Json(json!({
            "online": false,
            "url": base,
            "start_cmd": "./brain_trainer/run.sh",
            "error": format!("Trainer returned HTTP {}", resp.status())
        }))
        .into_response(),
        Err(_) => Json(json!({
            "online": false,
            "url": base,
            "start_cmd": "./brain_trainer/run.sh"
        }))
        .into_response(),
    }
}

async fn api_trainer_get(
    State(state): State<AppState>,
    axum::extract::Path(rest): axum::extract::Path<String>,
    axum::extract::OriginalUri(orig): axum::extract::OriginalUri,
) -> Response {
    let base = trainer_base_url();
    let query = orig.query().map(|q| format!("?{q}")).unwrap_or_default();
    let url = format!("{base}/api/{rest}{query}");
    let is_sse = rest.ends_with("/events");
    let mut req = state.inner.http_client.get(&url);
    if !is_sse {
        req = req.timeout(Duration::from_secs(15));
    }
    match req.send().await {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            let ct = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .cloned()
                .unwrap_or_else(|| HeaderValue::from_static("application/json"));
            let disp = resp.headers().get(header::CONTENT_DISPOSITION).cloned();
            if is_sse {
                let stream = resp.bytes_stream();
                let mut builder = Response::builder()
                    .status(status)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .header(header::CACHE_CONTROL, "no-cache");
                if let Some(d) = disp {
                    builder = builder.header(header::CONTENT_DISPOSITION, d);
                }
                return builder
                    .body(axum::body::Body::from_stream(stream))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
            }
            let bytes = resp.bytes().await.unwrap_or_default();
            let mut builder = Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, ct);
            if let Some(d) = disp {
                builder = builder.header(header::CONTENT_DISPOSITION, d);
            }
            builder
                .body(axum::body::Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "online": false,
                "url": base,
                "start_cmd": "./brain_trainer/run.sh",
                "error": format!("Brain Trainer offline: {e}")
            })),
        )
            .into_response(),
    }
}

async fn api_trainer_post(
    State(state): State<AppState>,
    axum::extract::Path(rest): axum::extract::Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let base = trainer_base_url();
    let url = format!("{base}/api/{rest}");
    match state
        .inner
        .http_client
        .post(&url)
        .timeout(Duration::from_secs(60))
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await
    {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            let bytes = resp.bytes().await.unwrap_or_default();
            Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "online": false,
                "url": base,
                "start_cmd": "./brain_trainer/run.sh",
                "error": format!("Brain Trainer offline: {e}")
            })),
        )
            .into_response(),
    }
}

async fn proxy_trainer_html(state: &AppState, path: &str) -> Response {
    let base = trainer_base_url();
    let url = format!("{base}{path}");
    match state
        .inner
        .http_client
        .get(&url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
    {
        Ok(resp) => {
            let status = StatusCode::from_u16(resp.status().as_u16())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            let bytes = resp.bytes().await.unwrap_or_default();
            Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
                .body(axum::body::Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; charset=utf-8"))],
            format!("Brain Trainer backend ({base}) is offline. Start it with ./brain_trainer/run.sh ({e})"),
        )
            .into_response(),
    }
}

async fn api_trainer_report(State(state): State<AppState>) -> Response {
    proxy_trainer_html(&state, "/report").await
}

async fn api_trainer_dialin(State(state): State<AppState>) -> Response {
    proxy_trainer_html(&state, "/dialin").await
}

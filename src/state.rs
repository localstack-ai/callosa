use crate::cognitive::thalamus::ThalamusManager;
use crate::config::AppConfig;
use crate::discovery::{
    scan_network, DiscoveredLocira, DiscoveredServer, DiscoveryResult, LociraBrain,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc, RwLock};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityEvent {
    pub ts_ms: u64,
    pub kind: String,
    pub request_id: String,
    pub model: String,
    pub summary: String,
    pub meta: Value,
}

impl ActivityEvent {
    pub fn now(
        kind: impl Into<String>,
        request_id: impl Into<String>,
        model: impl Into<String>,
        summary: impl Into<String>,
        meta: Value,
    ) -> Self {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Self {
            ts_ms,
            kind: kind.into(),
            request_id: request_id.into(),
            model: model.into(),
            summary: summary.into(),
            meta,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentUrls {
    pub local_agent_url: String,
    pub lan_agent_url: Option<String>,
    pub local_gui_url: String,
    pub lan_gui_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusPayload {
    pub config: AppConfig,
    pub bind_host: String,
    pub bind_port: u16,
    pub urls: AgentUrls,
    pub discovery: DiscoveryResult,
    pub effective_default_model: Option<String>,
    pub effective_mounted_brains: Vec<String>,
    pub cognitive_active: bool,
    pub recent_activity: Vec<ActivityEvent>,
}

#[derive(Clone)]
pub struct AppState {
    pub inner: Arc<AppStateInner>,
}

pub struct AppStateInner {
    pub config: RwLock<AppConfig>,
    pub state_path: PathBuf,
    pub discovery: RwLock<DiscoveryResult>,
    pub activity_log: RwLock<VecDeque<ActivityEvent>>,
    pub events_tx: broadcast::Sender<ActivityEvent>,
    pub http_client: reqwest::Client,
    pub thalamus: ThalamusManager,
    pub rebind_tx: RwLock<Option<mpsc::Sender<TcpListener>>>,
    pub active_bind: RwLock<(String, u16)>,
    pub brains_user_set: RwLock<bool>,
}

impl AppState {
    pub fn new(
        config: AppConfig,
        state_path: PathBuf,
        rebind_tx: Option<mpsc::Sender<TcpListener>>,
    ) -> Self {
        let bind_host = config.server.host.clone();
        let bind_port = config.server.port;
        let brains_user_set = !config.selection.mounted_brains.is_empty();
        let (events_tx, _) = broadcast::channel(256);
        let http_client = reqwest::Client::builder()
            .pool_max_idle_per_host(16)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            inner: Arc::new(AppStateInner {
                config: RwLock::new(config),
                state_path,
                discovery: RwLock::new(DiscoveryResult::default()),
                activity_log: RwLock::new(VecDeque::with_capacity(150)),
                events_tx,
                thalamus: ThalamusManager::new(http_client.clone()),
                http_client,
                rebind_tx: RwLock::new(rebind_tx),
                active_bind: RwLock::new((bind_host, bind_port)),
                brains_user_set: RwLock::new(brains_user_set),
            }),
        }
    }

    pub async fn emit_activity(&self, evt: ActivityEvent) {
        {
            let mut log = self.inner.activity_log.write().await;
            if log.len() >= 150 {
                log.pop_front();
            }
            log.push_back(evt.clone());
        }
        let _ = self.inner.events_tx.send(evt);
    }

    pub async fn save_config(&self) -> Result<(), String> {
        let cfg = self.inner.config.read().await.clone();
        cfg.save_atomic(&self.inner.state_path)
    }

    pub async fn set_discovery_snapshot(&self, res: DiscoveryResult) {
        {
            let mut disc = self.inner.discovery.write().await;
            *disc = res;
        }
        self.reconcile_selection_with_discovery().await;
    }

    pub async fn run_rescan(&self) -> StatusPayload {
        let (cfg, self_port) = {
            let c = self.inner.config.read().await.clone();
            let (_, p) = *self.inner.active_bind.read().await;
            (c, p)
        };
        let res = scan_network(&self.inner.http_client, &cfg, self_port).await;
        self.set_discovery_snapshot(res).await;

        let status = self.status_payload().await;
        let summary = format!(
            "Scan complete in {} ms: {} LLM server(s), {} model(s), Locira {}",
            status.discovery.scan_duration_ms,
            status.discovery.servers.len(),
            status.discovery.models_index.len(),
            if status.discovery.locira.is_some() {
                "connected"
            } else {
                "offline"
            }
        );
        self.emit_activity(ActivityEvent::now(
            "scan",
            "system",
            status.effective_default_model.clone().unwrap_or_default(),
            summary,
            serde_json::json!({
                "servers": status.discovery.servers.len(),
                "models": status.discovery.models_index.len(),
                "locira": status.discovery.locira.is_some(),
            }),
        ))
        .await;

        status
    }

    async fn reconcile_selection_with_discovery(&self) {
        let disc = self.inner.discovery.read().await.clone();
        let user_set_brains = *self.inner.brains_user_set.read().await;
        let mut cfg = self.inner.config.write().await;
        let mut changed = false;

        let current_model_valid = cfg
            .selection
            .default_model
            .as_ref()
            .map(|m| disc.models_index.contains_key(m))
            .unwrap_or(false);

        if !current_model_valid {
            let auto_model = disc
                .servers
                .first()
                .and_then(|s| s.models.first())
                .cloned();
            if auto_model.is_some() && cfg.selection.default_model != auto_model {
                cfg.selection.default_model = auto_model;
                changed = true;
            }
        }

        if let Some(loc) = &disc.locira {
            if !user_set_brains && cfg.selection.mounted_brains.is_empty() {
                let initial = if !loc.default_brain.is_empty() {
                    vec![loc.default_brain.clone()]
                } else if let Some(first) = disc.locira_brains.first() {
                    vec![first.id.clone()]
                } else {
                    vec!["core".to_string()]
                };
                if !initial.is_empty() {
                    cfg.selection.mounted_brains = initial;
                    changed = true;
                }
            } else if !disc.locira_brains.is_empty() {
                let available: Vec<&str> = disc.locira_brains.iter().map(|b| b.id.as_str()).collect();
                let filtered: Vec<String> = cfg
                    .selection
                    .mounted_brains
                    .iter()
                    .filter(|b| available.contains(&b.as_str()))
                    .cloned()
                    .collect();
                if filtered != cfg.selection.mounted_brains && !filtered.is_empty() {
                    cfg.selection.mounted_brains = filtered;
                    changed = true;
                }
            }
        }

        let snapshot = cfg.clone();
        drop(cfg);
        if changed {
            let _ = snapshot.save_atomic(&self.inner.state_path);
        }
    }

    pub async fn effective_default_model(&self) -> Option<(DiscoveredServer, String)> {
        let cfg = self.inner.config.read().await;
        let disc = self.inner.discovery.read().await;

        if let Some(def) = &cfg.selection.default_model {
            if let Some(srv) = disc.models_index.get(def) {
                return Some((srv.clone(), def.clone()));
            }
        }
        if let Some(srv) = disc.servers.first() {
            if let Some(m) = srv.models.first() {
                return Some((srv.clone(), m.clone()));
            }
        }
        None
    }

    pub async fn resolve_upstream(&self, requested_model: &str) -> Option<(DiscoveredServer, String)> {
        let req = requested_model.trim();
        let is_alias = req.is_empty()
            || matches!(req.to_ascii_lowercase().as_str(), "local" | "default" | "auto");

        if !is_alias {
            let disc = self.inner.discovery.read().await;
            if let Some(srv) = disc.models_index.get(req) {
                return Some((srv.clone(), req.to_string()));
            }
        }
        self.effective_default_model().await
    }

    pub async fn locira_info(&self) -> Option<DiscoveredLocira> {
        self.inner.discovery.read().await.locira.clone()
    }

    pub async fn locira_brains(&self) -> Vec<LociraBrain> {
        self.inner.discovery.read().await.locira_brains.clone()
    }

    pub async fn status_payload(&self) -> StatusPayload {
        let cfg = self.inner.config.read().await.clone();
        let disc = self.inner.discovery.read().await.clone();
        let (bind_host, bind_port) = self.inner.active_bind.read().await.clone();
        let recent_activity: Vec<ActivityEvent> = self
            .inner
            .activity_log
            .read()
            .await
            .iter()
            .cloned()
            .collect();

        let effective_default_model = cfg
            .selection
            .default_model
            .clone()
            .filter(|m| disc.models_index.contains_key(m))
            .or_else(|| disc.servers.first().and_then(|s| s.models.first().cloned()));

        let effective_mounted_brains = cfg.selection.mounted_brains.clone();
        let cognitive_active = cfg.cognitive.enabled
            && disc.locira.is_some()
            && !effective_mounted_brains.is_empty();

        let lan_ip = disc.local_lan_ip.as_deref();
        let urls = AgentUrls {
            local_agent_url: format!("http://127.0.0.1:{bind_port}/v1"),
            lan_agent_url: if bind_host == "0.0.0.0" {
                lan_ip.map(|ip| format!("http://{ip}:{bind_port}/v1"))
            } else {
                None
            },
            local_gui_url: format!("http://127.0.0.1:{bind_port}"),
            lan_gui_url: if bind_host == "0.0.0.0" {
                lan_ip.map(|ip| format!("http://{ip}:{bind_port}"))
            } else {
                None
            },
        };

        StatusPayload {
            config: cfg,
            bind_host,
            bind_port,
            urls,
            discovery: disc,
            effective_default_model,
            effective_mounted_brains,
            cognitive_active,
            recent_activity,
        }
    }
}

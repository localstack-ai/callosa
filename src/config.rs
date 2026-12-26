use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub auto_open_browser: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8790,
            auto_open_browser: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkConfig {
    pub enable_lan_scan: bool,
    pub scan_ports: Vec<u16>,
    pub locira_port: u16,
    pub scan_timeout_ms: u64,
    pub manual_llm_urls: Vec<String>,
    pub locira_url_override: String,
    pub upstream_api_key: String,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            enable_lan_scan: true,
            scan_ports: vec![8000, 8080, 11434, 1234, 5000, 5001, 8081, 3000],
            locira_port: 8777,
            scan_timeout_ms: 250,
            manual_llm_urls: Vec::new(),
            locira_url_override: String::new(),
            upstream_api_key: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CognitiveConfig {
    pub enabled: bool,
    pub enable_subconscious: bool,
    pub enable_conscious_verbs: bool,
    pub hide_injected_xml_downstream: bool,
    pub continuation_mode: String, // "auto" | "prefix" | "bounded"
    pub cache_prompt: bool,
    pub enable_locira_telemetry: bool,
    pub subconscious_top_k: usize,
    pub injection_style: String,          // "xml" | "inner_voice"
    pub inner_voice_format: String,       // "conversational" | "raw"
    pub inner_voice_prompt_mode: String,  // "universal_gated" | "conversational" | "standard"
    pub echo_inner_voice_downstream: bool,
}

impl Default for CognitiveConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            enable_subconscious: true,
            enable_conscious_verbs: true,
            hide_injected_xml_downstream: false,
            continuation_mode: "auto".to_string(),
            cache_prompt: true,
            enable_locira_telemetry: true,
            subconscious_top_k: 6,
            injection_style: "xml".to_string(),
            inner_voice_format: "conversational".to_string(),
            inner_voice_prompt_mode: "universal_gated".to_string(),
            echo_inner_voice_downstream: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ThalamusConfig {
    pub mode: String, // "off" | "shadow" | "tier1" | "tier2" | "cascade"
    pub tier1_bundle_path: String,
    pub tier1_threads: usize,
    pub tier1_tau_inject: f64,
    pub tier1_tau_loop: f64,
    pub tier1_prefilter_ratio: f64,
    pub tier1_top_k: usize,
    pub tier1_timeout_ms: u64,
    pub loop_min_streak: usize,
    pub loop_min_clause: usize,
    pub tier2_gguf_path: String,
    pub tier2_server_url: String,
    pub tier2_llama_server_bin: String,
    pub tier2_ctx_size: usize,
    pub tier2_cache_reuse: usize,
    pub tier2_tau_inject: Option<f64>,
    pub tier2_tau_wrap_up: Option<f64>,
    pub tier2_literal_fallback: bool,
    pub tier2_threads: usize,
    pub tier2_timeout_ms: u64,
    pub fallback_to_heuristic: bool,
}

impl Default for ThalamusConfig {
    fn default() -> Self {
        Self {
            mode: "off".to_string(),
            tier1_bundle_path: String::new(),
            tier1_threads: 4,
            tier1_tau_inject: 0.45,
            tier1_tau_loop: 0.65,
            tier1_prefilter_ratio: 0.35,
            tier1_top_k: 3,
            tier1_timeout_ms: 250,
            loop_min_streak: 2,
            loop_min_clause: 5,
            tier2_gguf_path: String::new(),
            tier2_server_url: String::new(),
            tier2_llama_server_bin: String::new(),
            tier2_ctx_size: 2048,
            tier2_cache_reuse: 0,
            tier2_tau_inject: Some(0.35),
            tier2_tau_wrap_up: None,
            tier2_literal_fallback: true,
            tier2_threads: 8,
            tier2_timeout_ms: 1200,
            fallback_to_heuristic: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MonitorConfig {
    pub min_clause_tokens: usize,
    pub max_window_tokens: usize,
    pub max_entity_anchors: usize,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            min_clause_tokens: 12,
            max_window_tokens: 32,
            max_entity_anchors: 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GateConfig {
    pub threshold_scale: f64,
    pub cooldown_tokens: usize,
    pub max_subconscious_interrupts: usize,
    pub max_conscious_calls: usize,
    pub whisper_max_tokens: usize,
    pub mem_max_tokens: usize,
    pub conflict_boost: f64,
    pub title_overlap_threshold: f64,
    pub region_priority: BTreeMap<String, f64>,
    pub thresholds: BTreeMap<String, f64>,
}

impl Default for GateConfig {
    fn default() -> Self {
        let mut region_priority = BTreeMap::new();
        region_priority.insert("amygdala".to_string(), 1.60);
        region_priority.insert("pfc".to_string(), 1.40);
        region_priority.insert("basal_ganglia".to_string(), 1.25);
        region_priority.insert("neocortex".to_string(), 1.00);
        region_priority.insert("temporal".to_string(), 0.90);
        region_priority.insert("occipital".to_string(), 0.85);
        region_priority.insert("hippocampus".to_string(), 0.75);

        let mut thresholds = BTreeMap::new();
        thresholds.insert("tau_amyg".to_string(), 0.68);
        thresholds.insert("tau_conflict".to_string(), 0.74);
        thresholds.insert("tau_pfc".to_string(), 0.76);
        thresholds.insert("tau_play".to_string(), 0.78);
        thresholds.insert("tau_neocortex".to_string(), 0.80);
        thresholds.insert("tau_bridge".to_string(), 0.82);
        thresholds.insert("tau_hipp".to_string(), 0.88);

        Self {
            threshold_scale: 1.0,
            cooldown_tokens: 48,
            max_subconscious_interrupts: 4,
            max_conscious_calls: 8,
            whisper_max_tokens: 260,
            mem_max_tokens: 400,
            conflict_boost: 1.25,
            title_overlap_threshold: 0.45,
            region_priority,
            thresholds,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct SelectionConfig {
    pub default_model: Option<String>,
    pub mounted_brains: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MindsEyeConfig {
    pub enabled: bool,
    pub url: String,
    pub timeout_ms: u64,
    pub inject_on_verified: bool,
    pub max_injections_per_turn: usize,
}

impl Default for MindsEyeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            url: "http://127.0.0.1:8777".to_string(),
            timeout_ms: 350,
            inject_on_verified: true,
            max_injections_per_turn: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub network: NetworkConfig,
    pub cognitive: CognitiveConfig,
    pub monitor: MonitorConfig,
    pub gate: GateConfig,
    pub thalamus: ThalamusConfig,
    pub minds_eye: MindsEyeConfig,
    pub selection: SelectionConfig,
}

impl AppConfig {
    pub fn default_state_path() -> PathBuf {
        let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from(".config"));
        base.join("callosa").join("state.json")
    }

    pub fn legacy_state_path() -> PathBuf {
        let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from(".config"));
        base.join("callosa-next").join("state.json")
    }

    pub fn default_models_dir() -> PathBuf {
        let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".local/share"));
        base.join("callosa").join("models")
    }

    pub fn autodetect_thalamus_asset_in(extra_dir: Option<&Path>, filename: &str) -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = extra_dir {
            candidates.push(dir.join(filename));
        }
        candidates.push(Self::default_models_dir().join(filename));
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("models").join(filename));
            }
        }
        candidates.push(PathBuf::from("models").join(filename));
        candidates.push(
            PathBuf::from("thalamus_training")
                .join("downloads")
                .join(filename),
        );
        candidates.into_iter().find(|p| p.is_file())
    }

    pub fn autodetect_thalamus_asset(filename: &str) -> Option<PathBuf> {
        let env_dir = std::env::var_os("CALLOSA_MODELS_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::autodetect_thalamus_asset_in(env_dir.as_deref(), filename)
    }

    pub fn load_or_default(path: &Path) -> Self {
        let legacy = if path == Self::default_state_path() {
            Some(Self::legacy_state_path())
        } else {
            None
        };
        Self::load_or_migrate(path, legacy.as_deref())
    }

    pub fn load_or_migrate(path: &Path, legacy_path: Option<&Path>) -> Self {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(mut cfg) = serde_json::from_str::<AppConfig>(&raw) {
                cfg.normalize();
                return cfg;
            }
        } else if let Some(old) = legacy_path {
            if let Ok(raw) = fs::read_to_string(old) {
                if let Ok(mut cfg) = serde_json::from_str::<AppConfig>(&raw) {
                    cfg.normalize();
                    let _ = cfg.save_atomic(path);
                    return cfg;
                }
            }
        }
        Self::default()
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create config dir {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize config: {e}"))?;
        let tmp_path =
            path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        let mut file = fs::File::create(&tmp_path)
            .map_err(|e| format!("Failed to create temp config {}: {e}", tmp_path.display()))?;
        if let Err(e) = file.write_all(body.as_bytes()) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("Failed to write temp config: {e}"));
        }
        if let Err(e) = file.sync_all() {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("Failed to flush temp config: {e}"));
        }
        drop(file);
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("Failed to replace config {}: {e}", path.display()));
        }
        Ok(())
    }

    pub fn normalize(&mut self) {
        self.server.host = self.server.host.trim().to_string();
        if self.server.host.is_empty() {
            self.server.host = "0.0.0.0".to_string();
        }
        let mut dedup_ports = Vec::new();
        for &p in &self.network.scan_ports {
            if p > 0 && !dedup_ports.contains(&p) {
                dedup_ports.push(p);
                if dedup_ports.len() >= 64 {
                    break;
                }
            }
        }
        self.network.scan_ports = if dedup_ports.is_empty() {
            NetworkConfig::default().scan_ports
        } else {
            dedup_ports
        };

        let mut dedup_urls = Vec::new();
        for u in &self.network.manual_llm_urls {
            let t = u.trim();
            if !t.is_empty() && !dedup_urls.iter().any(|x| x == t) {
                dedup_urls.push(t.to_string());
                if dedup_urls.len() >= 32 {
                    break;
                }
            }
        }
        self.network.manual_llm_urls = dedup_urls;

        let mut dedup_brains = Vec::new();
        for b in &self.selection.mounted_brains {
            let t = b.trim();
            if !t.is_empty() && !dedup_brains.iter().any(|x| x == t) {
                dedup_brains.push(t.to_string());
            }
        }
        self.selection.mounted_brains = dedup_brains;

        self.network.scan_timeout_ms = self.network.scan_timeout_ms.clamp(80, 5000);
        if self.network.locira_port == 0 {
            self.network.locira_port = 8777;
        }
        let cm = self.cognitive.continuation_mode.to_lowercase();
        self.cognitive.continuation_mode = match cm.as_str() {
            "prefix" | "bounded" | "auto" => cm,
            _ => "auto".to_string(),
        };
        self.cognitive.subconscious_top_k = self.cognitive.subconscious_top_k.clamp(1, 24);
        let style = self.cognitive.injection_style.trim().to_ascii_lowercase();
        self.cognitive.injection_style = match style.as_str() {
            "inner_voice" | "xml" => style,
            _ => "xml".to_string(),
        };
        let iv_fmt = self.cognitive.inner_voice_format.trim().to_ascii_lowercase();
        self.cognitive.inner_voice_format = match iv_fmt.as_str() {
            "conversational" | "raw" => iv_fmt,
            _ => "conversational".to_string(),
        };
        let iv_pm = self.cognitive.inner_voice_prompt_mode.trim().to_ascii_lowercase();
        self.cognitive.inner_voice_prompt_mode = match iv_pm.as_str() {
            "universal_gated" | "conversational" | "standard" => iv_pm,
            _ => "universal_gated".to_string(),
        };

        let tm = self.thalamus.mode.trim().to_ascii_lowercase();
        self.thalamus.mode = match tm.as_str() {
            "off" | "shadow" | "tier1" | "tier2" | "cascade" => tm,
            _ => "off".to_string(),
        };
        self.thalamus.tier1_bundle_path = self.thalamus.tier1_bundle_path.trim().to_string();
        self.thalamus.tier1_threads = self.thalamus.tier1_threads.clamp(1, 16);
        self.thalamus.tier1_tau_inject = if self.thalamus.tier1_tau_inject.is_finite() {
            self.thalamus.tier1_tau_inject.clamp(0.05, 0.95)
        } else {
            0.45
        };
        self.thalamus.tier1_tau_loop = if self.thalamus.tier1_tau_loop.is_finite() {
            self.thalamus.tier1_tau_loop.clamp(0.05, 0.95)
        } else {
            0.65
        };
        self.thalamus.tier1_prefilter_ratio = if self.thalamus.tier1_prefilter_ratio.is_finite() {
            self.thalamus.tier1_prefilter_ratio.clamp(0.0, 2.0)
        } else {
            0.35
        };
        self.thalamus.tier1_top_k = self.thalamus.tier1_top_k.clamp(1, 10);
        self.thalamus.tier1_timeout_ms = self.thalamus.tier1_timeout_ms.clamp(5, 5000);
        self.thalamus.loop_min_streak = self.thalamus.loop_min_streak.clamp(1, 10);
        self.thalamus.loop_min_clause = self.thalamus.loop_min_clause.clamp(1, 50);
        self.thalamus.tier2_gguf_path = self.thalamus.tier2_gguf_path.trim().to_string();
        self.thalamus.tier2_server_url = self.thalamus.tier2_server_url.trim().trim_end_matches('/').to_string();
        self.thalamus.tier2_llama_server_bin = self.thalamus.tier2_llama_server_bin.trim().to_string();
        self.thalamus.tier2_ctx_size = self.thalamus.tier2_ctx_size.clamp(512, 8192);
        self.thalamus.tier2_cache_reuse = self.thalamus.tier2_cache_reuse.clamp(0, 512);
        self.thalamus.tier2_tau_inject = self
            .thalamus
            .tier2_tau_inject
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.01, 0.99));
        self.thalamus.tier2_tau_wrap_up = self
            .thalamus
            .tier2_tau_wrap_up
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.01, 0.99));
        self.thalamus.tier2_threads = self.thalamus.tier2_threads.clamp(1, 32);
        self.thalamus.tier2_timeout_ms = self.thalamus.tier2_timeout_ms.clamp(50, 10000);
        self.minds_eye.url = self.minds_eye.url.trim().trim_end_matches('/').to_string();
        if self.minds_eye.url.is_empty() {
            self.minds_eye.url = "http://127.0.0.1:8777".to_string();
        }
        self.minds_eye.timeout_ms = self.minds_eye.timeout_ms.clamp(50, 3000);
        self.minds_eye.max_injections_per_turn = self.minds_eye.max_injections_per_turn.clamp(0, 6);
        self.monitor.min_clause_tokens = self.monitor.min_clause_tokens.clamp(4, 120);
        self.monitor.max_window_tokens = self
            .monitor
            .max_window_tokens
            .max(self.monitor.min_clause_tokens)
            .clamp(8, 256);
        self.monitor.max_entity_anchors = self.monitor.max_entity_anchors.clamp(0, 12);

        self.gate.threshold_scale = if self.gate.threshold_scale.is_finite() {
            self.gate.threshold_scale.clamp(0.4, 2.0)
        } else {
            1.0
        };
        self.gate.cooldown_tokens = self.gate.cooldown_tokens.clamp(0, 2000);
        self.gate.max_subconscious_interrupts = self.gate.max_subconscious_interrupts.clamp(0, 24);
        self.gate.max_conscious_calls = self.gate.max_conscious_calls.clamp(0, 24);
        self.gate.whisper_max_tokens = self.gate.whisper_max_tokens.clamp(40, 1000);
        self.gate.mem_max_tokens = self.gate.mem_max_tokens.clamp(60, 1200);
        self.gate.conflict_boost = if self.gate.conflict_boost.is_finite() {
            self.gate.conflict_boost.clamp(1.0, 3.0)
        } else {
            1.25
        };
        self.gate.title_overlap_threshold = if self.gate.title_overlap_threshold.is_finite() {
            self.gate.title_overlap_threshold.clamp(0.1, 1.0)
        } else {
            0.45
        };
        for val in self.gate.thresholds.values_mut() {
            *val = if val.is_finite() {
                val.clamp(0.05, 2.0)
            } else {
                0.80
            };
        }
        for val in self.gate.region_priority.values_mut() {
            *val = if val.is_finite() {
                val.clamp(0.0, 5.0)
            } else {
                1.0
            };
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.server.port == 0 {
            return Err("Proxy port must be between 1 and 65535".to_string());
        }
        if self.server.host.trim().is_empty() {
            return Err("Bind host cannot be empty".to_string());
        }
        Ok(())
    }

    pub fn apply_preset(&mut self, preset: &str) -> Result<(), String> {
        match preset.to_lowercase().as_str() {
            "quiet" => {
                self.gate.threshold_scale = 1.18;
                self.gate.cooldown_tokens = 120;
                self.gate.max_subconscious_interrupts = 2;
                self.monitor.min_clause_tokens = 18;
                self.monitor.max_window_tokens = 44;
            }
            "balanced" => {
                let def = Self::default();
                self.gate.threshold_scale = def.gate.threshold_scale;
                self.gate.cooldown_tokens = def.gate.cooldown_tokens;
                self.gate.max_subconscious_interrupts = def.gate.max_subconscious_interrupts;
                self.monitor.min_clause_tokens = def.monitor.min_clause_tokens;
                self.monitor.max_window_tokens = def.monitor.max_window_tokens;
            }
            "active" => {
                self.gate.threshold_scale = 0.88;
                self.gate.cooldown_tokens = 36;
                self.gate.max_subconscious_interrupts = 5;
                self.monitor.min_clause_tokens = 12;
                self.monitor.max_window_tokens = 36;
            }
            "neural_thalamus" => {
                self.cognitive.injection_style = "inner_voice".to_string();
                self.cognitive.inner_voice_format = "conversational".to_string();
                self.cognitive.inner_voice_prompt_mode = "universal_gated".to_string();
                self.cognitive.echo_inner_voice_downstream = false;
                self.cognitive.subconscious_top_k = 6;
                self.monitor.min_clause_tokens = 24;
                self.monitor.max_window_tokens = 40;
                self.gate.threshold_scale = 0.86;
                self.gate.cooldown_tokens = 150;
                self.gate.max_subconscious_interrupts = 6;
                self.gate.whisper_max_tokens = 320;
                self.gate.mem_max_tokens = 1200;
                self.thalamus.mode = "cascade".to_string();
                self.thalamus.tier1_prefilter_ratio = 0.35;
                self.thalamus.tier1_tau_inject = 0.45;
                self.thalamus.tier1_top_k = 3;
                self.thalamus.tier1_timeout_ms = self.thalamus.tier1_timeout_ms.max(250);
                self.thalamus.tier2_tau_inject = Some(0.35);
                self.thalamus.loop_min_clause = 5;
                self.thalamus.tier2_literal_fallback = true;
                if self.thalamus.tier1_bundle_path.trim().is_empty() {
                    if let Some(p) = Self::autodetect_thalamus_asset("tier1_nano_int8.zip") {
                        self.thalamus.tier1_bundle_path = p.to_string_lossy().to_string();
                    }
                }
                if self.thalamus.tier2_gguf_path.trim().is_empty()
                    && self.thalamus.tier2_server_url.trim().is_empty()
                {
                    if let Some(p) = Self::autodetect_thalamus_asset("qwen3-0.6b-Q8_0.gguf") {
                        self.thalamus.tier2_gguf_path = p.to_string_lossy().to_string();
                    }
                }
            }
            "focused_recall" => {
                self.cognitive.injection_style = "inner_voice".to_string();
                self.cognitive.inner_voice_format = "conversational".to_string();
                self.cognitive.inner_voice_prompt_mode = "universal_gated".to_string();
                self.cognitive.echo_inner_voice_downstream = false;
                self.cognitive.subconscious_top_k = 8;
                self.monitor.min_clause_tokens = 16;
                self.monitor.max_window_tokens = 40;
                self.gate.threshold_scale = 0.60;
                self.gate.cooldown_tokens = 150;
                self.gate.max_subconscious_interrupts = 6;
                self.gate.whisper_max_tokens = 320;
                self.gate.mem_max_tokens = 1200;
                self.thalamus.mode = "cascade".to_string();
                self.thalamus.tier1_prefilter_ratio = 0.15;
                self.thalamus.tier1_tau_inject = 0.35;
                self.thalamus.tier1_top_k = 5;
                self.thalamus.tier1_timeout_ms = self.thalamus.tier1_timeout_ms.max(250);
                self.thalamus.tier2_tau_inject = Some(0.30);
                self.thalamus.loop_min_clause = 5;
                self.thalamus.tier2_literal_fallback = true;
                if self.thalamus.tier1_bundle_path.trim().is_empty() {
                    if let Some(p) = Self::autodetect_thalamus_asset("tier1_nano_int8.zip") {
                        self.thalamus.tier1_bundle_path = p.to_string_lossy().to_string();
                    }
                }
                if self.thalamus.tier2_gguf_path.trim().is_empty()
                    && self.thalamus.tier2_server_url.trim().is_empty()
                {
                    if let Some(p) = Self::autodetect_thalamus_asset("qwen3-0.6b-Q8_0.gguf") {
                        self.thalamus.tier2_gguf_path = p.to_string_lossy().to_string();
                    }
                }
            }
            other => return Err(format!("Unknown preset: {other}")),
        }
        self.normalize();
        Ok(())
    }
}

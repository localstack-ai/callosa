use crate::config::AppConfig;
use futures::future::join_all;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredServer {
    pub id: String,
    pub label: String,
    pub host: String,
    pub port: u16,
    pub base_url: String,
    pub engine: String,
    pub latency_ms: f64,
    pub models: Vec<String>,
    #[serde(default)]
    pub model_metadata: BTreeMap<String, serde_json::Value>,
    pub is_local: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredLocira {
    pub url: String,
    pub latency_ms: f64,
    pub brain_count: usize,
    pub total_items: usize,
    pub default_brain: String,
    pub is_local: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LociraBrain {
    pub id: String,
    pub name: String,
    pub description: String,
    pub is_default: bool,
    pub item_count: usize,
    pub domain: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DiscoveryResult {
    pub servers: Vec<DiscoveredServer>,
    pub models_index: BTreeMap<String, DiscoveredServer>,
    pub locira: Option<DiscoveredLocira>,
    pub locira_brains: Vec<LociraBrain>,
    pub local_lan_ip: Option<String>,
    pub scanned_hosts: usize,
    pub scan_duration_ms: u64,
}

pub fn normalize_v1_base(raw_url: &str) -> String {
    let trimmed = raw_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    let Ok(mut parsed) = reqwest::Url::parse(trimmed) else {
        return trimmed.to_string();
    };
    let mut path = parsed.path().trim_end_matches('/').to_string();
    for suffix in ["/chat/completions", "/completions", "/messages", "/models"] {
        if path.ends_with(suffix) {
            path.truncate(path.len() - suffix.len());
            break;
        }
    }
    if path.is_empty() {
        path = "/v1".to_string();
    } else if !path.ends_with("/v1") && !path.contains("/v1/") {
        path = format!("{path}/v1");
    }
    parsed.set_path(&path);
    parsed.set_query(None);
    parsed.set_fragment(None);
    parsed.to_string().trim_end_matches('/').to_string()
}

fn strip_to_origin(raw_url: &str) -> String {
    let Ok(mut parsed) = reqwest::Url::parse(raw_url.trim()) else {
        return raw_url.trim().trim_end_matches('/').to_string();
    };
    parsed.set_path("");
    parsed.set_query(None);
    parsed.set_fragment(None);
    parsed.to_string().trim_end_matches('/').to_string()
}

fn is_ignored_iface(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low == "lo"
        || low.starts_with("docker")
        || low.starts_with("br-")
        || low.starts_with("veth")
        || low.starts_with("virbr")
        || low.starts_with("cni")
        || low.starts_with("flannel")
}

fn is_private_lan_v4(ip: Ipv4Addr) -> bool {
    let oct = ip.octets();
    oct[0] == 10
        || (oct[0] == 172 && (16..=31).contains(&oct[1]))
        || (oct[0] == 192 && oct[1] == 168)
}

pub fn get_lan_ipv4_addresses() -> (Option<String>, Vec<[u8; 3]>) {
    let mut primary_ip: Option<String> = None;
    let mut subnets: Vec<[u8; 3]> = Vec::new();
    let mut seen_subnets: BTreeSet<[u8; 3]> = BTreeSet::new();

    if let Ok(ifaces) = local_ip_address::list_afinet_netifas() {
        for (name, ip) in ifaces {
            if is_ignored_iface(&name) {
                continue;
            }
            if let IpAddr::V4(v4) = ip {
                if v4.is_loopback() || v4.is_link_local() || v4.is_unspecified() {
                    continue;
                }
                if primary_ip.is_none() && is_private_lan_v4(v4) {
                    primary_ip = Some(v4.to_string());
                }
                if is_private_lan_v4(v4) {
                    let oct = v4.octets();
                    let prefix = [oct[0], oct[1], oct[2]];
                    if seen_subnets.insert(prefix) {
                        subnets.push(prefix);
                    }
                }
            }
        }
    }

    if primary_ip.is_none() {
        if let Ok(IpAddr::V4(v4)) = local_ip_address::local_ip() {
            if !v4.is_loopback() {
                primary_ip = Some(v4.to_string());
                if is_private_lan_v4(v4) {
                    let oct = v4.octets();
                    let prefix = [oct[0], oct[1], oct[2]];
                    if seen_subnets.insert(prefix) {
                        subnets.push(prefix);
                    }
                }
            }
        }
    }

    (primary_ip, subnets)
}

pub fn read_arp_neighbors() -> Vec<Ipv4Addr> {
    let Ok(text) = fs::read_to_string("/proc/net/arp") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 4 {
            if cols[2] == "0x0" {
                continue;
            }
            if let Ok(ip) = cols[0].parse::<Ipv4Addr>() {
                if !ip.is_loopback() && !ip.is_unspecified() {
                    out.push(ip);
                }
            }
        }
    }
    out
}

fn infer_engine(port: u16, has_ollama_tags: bool) -> &'static str {
    if has_ollama_tags || port == 11434 {
        "Ollama"
    } else {
        match port {
            8000 => "vLLM / Radiance",
            8080 => "llama-server",
            1234 => "LM Studio",
            5000 | 5001 => "TabbyAPI / Kobold",
            8081 | 3000 => "Local Inference",
            _ => "OpenAI-Compatible",
        }
    }
}

fn is_local_host(host: &str, local_lan_ip: Option<&str>) -> bool {
    let low = host.to_ascii_lowercase();
    low == "127.0.0.1"
        || low == "localhost"
        || low == "::1"
        || local_lan_ip.map(|ip| ip == host).unwrap_or(false)
}

fn parse_models_payload(
    val: &serde_json::Value,
) -> (Vec<String>, BTreeMap<String, serde_json::Value>) {
    let arr = val
        .get("data")
        .and_then(|v| v.as_array())
        .or_else(|| val.get("models").and_then(|v| v.as_array()));
    let Some(items) = arr else {
        return (Vec::new(), BTreeMap::new());
    };
    let mut out = Vec::new();
    let mut meta = BTreeMap::new();
    for item in items {
        if let Some(id) = item
            .get("id")
            .or_else(|| item.get("name"))
            .or_else(|| item.get("model"))
            .and_then(|v| v.as_str())
        {
            let trimmed = id.trim();
            if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
                out.push(trimmed.to_string());
                if item.is_object() {
                    meta.insert(trimmed.to_string(), item.clone());
                }
            }
        }
    }
    (out, meta)
}

pub async fn probe_llm_server(
    client: &reqwest::Client,
    raw_url: &str,
    api_key: &str,
    timeout: Duration,
    local_lan_ip: Option<&str>,
) -> Option<DiscoveredServer> {
    let base_url = normalize_v1_base(raw_url);
    if base_url.is_empty() {
        return None;
    }
    let parsed = reqwest::Url::parse(&base_url).ok()?;
    let host = parsed.host_str()?.to_string();
    let port = parsed.port_or_known_default().unwrap_or(80);
    let models_url = format!("{base_url}/models");

    let start = Instant::now();
    let mut req = client.get(&models_url).timeout(timeout);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }

    let mut models: Vec<String> = Vec::new();
    let mut model_metadata: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut reachable = false;
    let mut ollama_used = false;

    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(json) = resp.json::<serde_json::Value>().await {
                let (m, meta) = parse_models_payload(&json);
                models = m;
                model_metadata = meta;
                reachable = true;
            }
        }
    }

    if (!reachable || models.is_empty()) && (port == 11434 || !reachable) {
        let origin = strip_to_origin(&base_url);
        let tags_url = format!("{origin}/api/tags");
        if let Ok(resp) = client.get(&tags_url).timeout(timeout).send().await {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<serde_json::Value>().await {
                    let (tag_models, meta) = parse_models_payload(&json);
                    if !tag_models.is_empty() {
                        models = tag_models;
                        model_metadata = meta;
                        reachable = true;
                        ollama_used = true;
                    }
                }
            }
        }
    }

    if !reachable || models.is_empty() {
        return None;
    }

    let latency_ms = (start.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    let engine = infer_engine(port, ollama_used).to_string();
    let is_local = is_local_host(&host, local_lan_ip);

    Some(DiscoveredServer {
        id: format!("{host}:{port}"),
        label: format!("{engine} ({host}:{port})"),
        host,
        port,
        base_url,
        engine,
        latency_ms,
        models,
        model_metadata,
        is_local,
    })
}

pub async fn probe_locira_server(
    client: &reqwest::Client,
    raw_url: &str,
    timeout: Duration,
    local_lan_ip: Option<&str>,
) -> Option<(DiscoveredLocira, Vec<LociraBrain>)> {
    let url = raw_url.trim().trim_end_matches('/').to_string();
    if url.is_empty() {
        return None;
    }
    let parsed = reqwest::Url::parse(&url).ok()?;
    let host = parsed.host_str()?.to_string();
    let brains_url = format!("{url}/v1/brains");

    let start = Instant::now();
    let resp = client.get(&brains_url).timeout(timeout).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let data = resp.json::<serde_json::Value>().await.ok()?;
    let latency_ms = (start.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
    let default_brain = data
        .get("default_brain")
        .and_then(|v| v.as_str())
        .unwrap_or("core")
        .to_string();

    let mut brains = Vec::new();
    let mut total_items = 0usize;

    if let Some(arr) = data.get("brains").and_then(|v| v.as_array()) {
        for b in arr {
            let Some(obj) = b.as_object() else { continue };
            let id = obj
                .get("id")
                .or_else(|| obj.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if id.is_empty() {
                continue;
            }
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(&id)
                .to_string();
            let description = obj
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let domain = obj
                .get("domain")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let items = obj
                .get("stats")
                .and_then(|s| s.get("items"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let is_default = obj
                .get("is_default")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| id == default_brain);

            total_items += items;
            brains.push(LociraBrain {
                id,
                name,
                description,
                is_default,
                item_count: items,
                domain,
            });
        }
    }

    let info = DiscoveredLocira {
        url,
        latency_ms,
        brain_count: brains.len(),
        total_items,
        default_brain,
        is_local: is_local_host(&host, local_lan_ip),
    };

    Some((info, brains))
}

fn read_locira_runtime_json() -> Option<String> {
    let home = std::env::var_os("LOCIRA_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".locira")))?;
    let raw = fs::read_to_string(home.join("ui-runtime.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    val.get("url")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

async fn tcp_port_open(addr: SocketAddr, timeout: Duration, sem: Arc<Semaphore>) -> Option<SocketAddr> {
    let _permit = sem.acquire_owned().await.ok()?;
    match tokio::time::timeout(timeout, TcpStream::connect(addr)).await {
        Ok(Ok(_stream)) => Some(addr),
        _ => None,
    }
}

pub async fn scan_network(
    client: &reqwest::Client,
    config: &AppConfig,
    self_port: u16,
) -> DiscoveryResult {
    let scan_start = Instant::now();
    let (local_lan_ip, subnets) = get_lan_ipv4_addresses();
    let lan_ip_ref = local_lan_ip.as_deref();
    let tcp_timeout = Duration::from_millis(config.network.scan_timeout_ms);
    let http_timeout = Duration::from_millis((config.network.scan_timeout_ms * 4).clamp(750, 2500));

    let mut candidate_hosts: BTreeSet<Ipv4Addr> = BTreeSet::new();
    candidate_hosts.insert(Ipv4Addr::LOCALHOST);

    if config.network.enable_lan_scan {
        for neighbor in read_arp_neighbors() {
            candidate_hosts.insert(neighbor);
        }
        for prefix in &subnets {
            for last in 1..=254u8 {
                candidate_hosts.insert(Ipv4Addr::new(prefix[0], prefix[1], prefix[2], last));
            }
        }
    }

    let scanned_hosts = candidate_hosts.len();
    let mut ports_to_scan: BTreeSet<u16> = config.network.scan_ports.iter().copied().collect();
    ports_to_scan.insert(config.network.locira_port);

    let sem = Arc::new(Semaphore::new(128));
    let mut tcp_futures = Vec::new();

    for ip in &candidate_hosts {
        let is_self_ip = ip.is_loopback()
            || local_lan_ip
                .as_deref()
                .and_then(|s| s.parse::<Ipv4Addr>().ok())
                .map(|lip| lip == *ip)
                .unwrap_or(false);
        for &port in &ports_to_scan {
            if port == 0 || (is_self_ip && port == self_port) {
                continue;
            }
            let addr = SocketAddr::new(IpAddr::V4(*ip), port);
            tcp_futures.push(tcp_port_open(addr, tcp_timeout, Arc::clone(&sem)));
        }
    }

    let open_addrs: Vec<SocketAddr> = join_all(tcp_futures)
        .await
        .into_iter()
        .flatten()
        .collect();

    let mut llm_urls: BTreeSet<String> = BTreeSet::new();
    let mut locira_candidates: Vec<String> = Vec::new();

    if !config.network.locira_url_override.trim().is_empty() {
        locira_candidates.push(config.network.locira_url_override.trim().to_string());
    }
    if let Ok(env_url) = std::env::var("CALLOSA_LOCIRA_URL") {
        if !env_url.trim().is_empty() {
            locira_candidates.push(env_url.trim().to_string());
        }
    }
    if let Some(rt_url) = read_locira_runtime_json() {
        locira_candidates.push(rt_url);
    }
    locira_candidates.push(format!("http://127.0.0.1:{}", config.network.locira_port));

    for addr in open_addrs {
        if addr.port() == config.network.locira_port {
            let url = format!("http://{}:{}", addr.ip(), addr.port());
            if !locira_candidates.contains(&url) {
                locira_candidates.push(url);
            }
        }
        if config.network.scan_ports.contains(&addr.port()) {
            llm_urls.insert(format!("http://{}:{}/v1", addr.ip(), addr.port()));
        }
    }

    for manual in &config.network.manual_llm_urls {
        let norm = normalize_v1_base(manual);
        if !norm.is_empty() {
            llm_urls.insert(norm);
        }
    }

    let llm_futs = llm_urls.iter().map(|u| {
        probe_llm_server(
            client,
            u,
            &config.network.upstream_api_key,
            http_timeout,
            lan_ip_ref,
        )
    });

    let mut servers: Vec<DiscoveredServer> = join_all(llm_futs)
        .await
        .into_iter()
        .flatten()
        .collect();

    servers.sort_by(|a, b| {
        b.is_local
            .cmp(&a.is_local)
            .then_with(|| a.latency_ms.total_cmp(&b.latency_ms))
            .then_with(|| a.host.cmp(&b.host))
            .then_with(|| a.port.cmp(&b.port))
    });

    let mut models_index: BTreeMap<String, DiscoveredServer> = BTreeMap::new();
    for srv in &servers {
        for m in &srv.models {
            models_index
                .entry(m.clone())
                .or_insert_with(|| srv.clone());
        }
    }

    let mut seen_locira = BTreeSet::new();
    let ordered_locira: Vec<String> = locira_candidates
        .into_iter()
        .filter(|u| seen_locira.insert(u.trim_end_matches('/').to_string()))
        .collect();

    let locira_futs = ordered_locira
        .iter()
        .map(|u| probe_locira_server(client, u, http_timeout, lan_ip_ref));
    let locira_results = join_all(locira_futs).await;
    let found_locira = locira_results.into_iter().flatten().next();

    let (locira, locira_brains) = match found_locira {
        Some((info, brains)) => (Some(info), brains),
        None => (None, Vec::new()),
    };

    DiscoveryResult {
        servers,
        models_index,
        locira,
        locira_brains,
        local_lan_ip,
        scanned_hosts,
        scan_duration_ms: scan_start.elapsed().as_millis() as u64,
    }
}

use crate::cognitive::models::{Candidate, MemoryItem, VerbCall};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::OnceLock;
use std::time::Duration;

fn lex_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"--[A-Za-z0-9_-]+|[A-Za-z0-9_]+").expect("valid lexical regex"))
}

fn is_lexical_stopword(low: &str) -> bool {
    matches!(
        low,
        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "into" | "are" | "was"
            | "were" | "been" | "have" | "has" | "had" | "will" | "would" | "could" | "should"
            | "what" | "when" | "where" | "which" | "while" | "about" | "your" | "our" | "not"
            | "but" | "can" | "all" | "any" | "use" | "using" | "step" | "steps" | "plan"
    )
}

fn weighted_tokens(text: &str, base_mult: f64) -> HashMap<String, f64> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut mults: HashMap<String, f64> = HashMap::new();

    for m in lex_regex().find_iter(text) {
        let raw = m.as_str();
        let low = raw.to_ascii_lowercase();
        if low.len() < 3 || is_lexical_stopword(&low) {
            continue;
        }
        *counts.entry(low.clone()).or_insert(0) += 1;
        let mult = if raw.starts_with("--") && raw.len() >= 4 {
            2.2
        } else if raw.contains('_') && raw.len() >= 4 {
            2.6
        } else if raw.chars().any(|c| c.is_ascii_digit()) && raw.chars().any(|c| c.is_ascii_alphabetic()) {
            1.9
        } else if raw.len() >= 3 && raw.chars().all(|c| !c.is_ascii_lowercase()) {
            1.7
        } else {
            1.0
        };
        let prev = mults.entry(low).or_insert(0.0);
        if mult > *prev {
            *prev = mult;
        }
    }

    counts
        .into_iter()
        .map(|(tok, cnt)| {
            let m = mults.get(&tok).copied().unwrap_or(1.0);
            let w = (1.0 + (cnt as f64).ln()) * m * base_mult;
            (tok, w)
        })
        .collect()
}

pub fn lexical_similarity(query: &str, item: &MemoryItem) -> f64 {
    let qw = weighted_tokens(query, 1.0);
    if qw.is_empty() {
        return 0.0;
    }

    let mut dw = weighted_tokens(&item.content, 1.0);
    for (k, v) in weighted_tokens(&item.title, 1.35) {
        let cur = dw.entry(k).or_insert(0.0);
        if v > *cur {
            *cur = v;
        }
    }
    if !item.tags.is_empty() {
        for (k, v) in weighted_tokens(&item.tags.join(" "), 1.15) {
            let cur = dw.entry(k).or_insert(0.0);
            if v > *cur {
                *cur = v;
            }
        }
    }
    if dw.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0;
    for (k, q_val) in &qw {
        if let Some(d_val) = dw.get(k) {
            dot += q_val * d_val;
        }
    }
    if dot <= 0.0 {
        return 0.0;
    }
    let qn: f64 = qw.values().map(|v| v * v).sum::<f64>().sqrt();
    let dn: f64 = dw.values().map(|v| v * v).sum::<f64>().sqrt();
    if qn <= 0.0 || dn <= 0.0 {
        0.0
    } else {
        (dot / (qn * dn)).min(1.0)
    }
}

pub fn parse_http_memory(entry: &Value, default_brain: &str) -> Option<MemoryItem> {
    let id = entry.get("id")?.as_i64()?;
    let brain = entry
        .get("brain")
        .or_else(|| entry.get("layer"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_brain)
        .to_string();
    let region = entry
        .get("brain_region")
        .or_else(|| entry.get("region"))
        .or_else(|| entry.get("lobe"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| {
            let kind = entry
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match kind.as_str() {
                "warning" => "amygdala".to_string(),
                "playbook" | "rule" => "basal_ganglia".to_string(),
                _ => "neocortex".to_string(),
            }
        });
    let title = entry
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("Memory")
        .to_string();
    let content = entry
        .get("content")
        .or_else(|| entry.get("summary"))
        .or_else(|| entry.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let trust_score = entry
        .get("trust_score")
        .or_else(|| entry.get("trust"))
        .or_else(|| entry.get("breakdown").and_then(|b| b.get("trust")))
        .and_then(Value::as_f64)
        .unwrap_or(0.85);
    let stage = entry
        .get("stage")
        .or_else(|| entry.get("mastery_stage"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("graduated")
        .to_ascii_lowercase();
    let supersedes_id = entry.get("supersedes_id").and_then(Value::as_i64);
    let valid_from = entry
        .get("valid_from")
        .and_then(Value::as_str)
        .map(str::to_string);
    let valid_until = entry
        .get("valid_until")
        .and_then(Value::as_str)
        .map(str::to_string);
    let anchor_changed = entry
        .get("anchor_changed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tags = entry
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    Some(MemoryItem {
        id,
        brain,
        region,
        title,
        content,
        trust_score,
        stage,
        supersedes_id,
        valid_from,
        valid_until,
        anchor_changed,
        tags,
    })
}

fn is_core_layer(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "permanent" | "project" | "all"
    )
}

fn collect_target_brains(brains: &[String]) -> Vec<Option<String>> {
    let mut out: Vec<Option<String>> = Vec::new();
    let mut saw_core = false;
    for b in brains {
        let clean = b.trim();
        if clean.is_empty() {
            continue;
        }
        if is_core_layer(clean) {
            saw_core = true;
        } else if !out.iter().any(|x| x.as_deref() == Some(clean)) {
            out.push(Some(clean.to_string()));
        }
    }
    if saw_core || out.is_empty() {
        out.push(None);
    }
    out
}

#[derive(Clone)]
pub struct LociraClient {
    client: reqwest::Client,
    server_url: String,
    enable_telemetry: bool,
}

impl LociraClient {
    pub fn new(client: reqwest::Client, server_url: String, enable_telemetry: bool) -> Self {
        Self {
            client,
            server_url: server_url.trim_end_matches('/').to_string(),
            enable_telemetry,
        }
    }

    pub async fn recall(
        &self,
        query: &str,
        brains: &[String],
        regions: Option<&[String]>,
        as_of: Option<&str>,
        top_k: usize,
    ) -> Result<Vec<Candidate>, String> {
        let mut payload = json!({
            "query": query,
            "top_k": top_k,
        });
        if let Some(dt) = as_of {
            payload["as_of"] = json!(dt);
        }
        if let Some(regs) = regions {
            if !regs.is_empty() {
                payload["regions"] = json!(regs);
            }
        }

        let mut named_brains: Vec<String> = Vec::new();
        let mut core_layers: Vec<String> = Vec::new();
        for b in brains {
            let clean = b.trim();
            if clean.is_empty() {
                continue;
            }
            if is_core_layer(clean) {
                core_layers.push(clean.to_string());
            } else if !named_brains.iter().any(|x| x == clean) {
                named_brains.push(clean.to_string());
            }
        }

        if named_brains.is_empty() {
            let layers = if core_layers.is_empty() {
                brains.to_vec()
            } else {
                core_layers
            };
            let (mut cands, recall_id) = self
                .recall_single(query, &payload, regions, None, Some(&layers))
                .await?;
            cands.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
            cands.truncate(top_k);
            self.fire_telemetry(
                "recall_start",
                json!({"recall_id": recall_id, "query": query.chars().take(80).collect::<String>(), "hits": cands.len()}),
            );
            return Ok(cands);
        }

        let mut futs = Vec::new();
        for b_id in &named_brains {
            futs.push(self.recall_single(query, &payload, regions, Some(b_id.as_str()), None));
        }
        if !core_layers.is_empty() {
            futs.push(self.recall_single(query, &payload, regions, None, Some(&core_layers)));
        }

        let results = futures::future::join_all(futs).await;
        let mut merged: Vec<Candidate> = Vec::new();
        let mut seen: HashSet<(String, i64)> = HashSet::new();
        let mut last_err: Option<String> = None;
        let mut any_ok = false;
        let mut brief_id = "callosa".to_string();

        for res in results {
            match res {
                Ok((cands, bid)) => {
                    any_ok = true;
                    if !bid.is_empty() {
                        brief_id = bid;
                    }
                    for cand in cands {
                        let key = (cand.item.brain.clone(), cand.item.id);
                        if seen.insert(key) {
                            merged.push(cand);
                        }
                    }
                }
                Err(e) => last_err = Some(e),
            }
        }

        if !any_ok {
            return Err(last_err.unwrap_or_else(|| "Locira recall failed".to_string()));
        }

        merged.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        merged.truncate(top_k);
        self.fire_telemetry(
            "recall_start",
            json!({"recall_id": brief_id, "query": query.chars().take(80).collect::<String>(), "hits": merged.len()}),
        );
        Ok(merged)
    }

    async fn recall_single(
        &self,
        query: &str,
        payload: &Value,
        regions: Option<&[String]>,
        brain_id: Option<&str>,
        layers: Option<&[String]>,
    ) -> Result<(Vec<Candidate>, String), String> {
        let mut req = self
            .client
            .post(format!("{}/v1/recall", self.server_url))
            .timeout(Duration::from_millis(1800))
            .json(payload);

        if let Some(bid) = brain_id {
            req = req.query(&[("brain", bid)]).header("X-Locira-Brain", bid);
        } else if let Some(ls) = layers {
            if !ls.is_empty() {
                req = req.header("X-Locira-Layers", ls.join(","));
            }
        }

        let resp = req.send().await.map_err(|e| format!("Locira HTTP error: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Locira HTTP {}", resp.status()));
        }
        let data = resp
            .json::<Value>()
            .await
            .map_err(|e| format!("Locira JSON error: {e}"))?;

        let default_brain = brain_id.unwrap_or("core");
        let mut scored: Vec<Candidate> = Vec::new();
        let mut seen: HashSet<(String, i64)> = HashSet::new();

        for bucket in ["warnings", "playbooks_and_rules", "memories", "beliefs"] {
            let Some(arr) = data.get(bucket).and_then(Value::as_array) else {
                continue;
            };
            for entry in arr {
                let Some(mut item) = parse_http_memory(entry, default_brain) else {
                    continue;
                };
                if let Some(bid) = brain_id {
                    if bid != "core" {
                        item.brain = bid.to_string();
                    }
                }
                if let Some(regs) = regions {
                    if !regs.is_empty() && !regs.iter().any(|r| r == &item.region) {
                        continue;
                    }
                }
                let key = (item.brain.clone(), item.id);
                if !seen.insert(key) {
                    continue;
                }

                let breakdown = entry.get("breakdown");
                let raw_score = entry
                    .get("score")
                    .and_then(Value::as_f64)
                    .or_else(|| {
                        breakdown
                            .and_then(|b| b.get("final_score"))
                            .and_then(Value::as_f64)
                    })
                    .unwrap_or(0.0);
                let rerank = breakdown
                    .and_then(|b| b.get("rerank"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let lex = lexical_similarity(query, &item);
                let sim = raw_score.max(rerank * 0.85).max(lex).min(1.0);
                if sim > 0.05 {
                    scored.push(Candidate::new(item, sim));
                }
            }
        }

        let brief_id = data
            .get("brief_id")
            .and_then(Value::as_str)
            .unwrap_or("callosa")
            .to_string();
        Ok((scored, brief_id))
    }

    async fn fetch_viewer_graph(
        &self,
        brain_id: Option<&str>,
    ) -> (HashMap<i64, MemoryItem>, Vec<(i64, String, i64)>, Vec<Value>) {
        let mut items_req = self
            .client
            .get(format!("{}/v1/viewer/items", self.server_url))
            .timeout(Duration::from_secs(2));
        let mut edges_req = self
            .client
            .get(format!("{}/v1/viewer/edges", self.server_url))
            .timeout(Duration::from_secs(2));
        let mut beliefs_req = self
            .client
            .get(format!("{}/v1/beliefs", self.server_url))
            .timeout(Duration::from_secs(2));

        if let Some(bid) = brain_id {
            items_req = items_req.query(&[("brain", bid)]).header("X-Locira-Brain", bid);
            edges_req = edges_req.query(&[("brain", bid)]).header("X-Locira-Brain", bid);
            beliefs_req = beliefs_req
                .query(&[("brain", bid)])
                .header("X-Locira-Brain", bid);
        }

        let (items_res, edges_res, beliefs_res) =
            tokio::join!(items_req.send(), edges_req.send(), beliefs_req.send());

        let default_brain = brain_id.unwrap_or("core");
        let mut items_by_id: HashMap<i64, MemoryItem> = HashMap::new();
        if let Ok(resp) = items_res {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(arr) = val.get("items").and_then(Value::as_array) {
                        for d in arr {
                            if let Some(mut m) = parse_http_memory(d, default_brain) {
                                if let Some(bid) = brain_id {
                                    if bid != "core" {
                                        m.brain = bid.to_string();
                                    }
                                }
                                items_by_id.insert(m.id, m);
                            }
                        }
                    }
                }
            }
        }

        let mut edges: Vec<(i64, String, i64)> = Vec::new();
        if let Ok(resp) = edges_res {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(arr) = val.get("edges").and_then(Value::as_array) {
                        for e in arr {
                            if let (Some(src), Some(dst)) = (
                                e.get("src").and_then(Value::as_i64),
                                e.get("dst").and_then(Value::as_i64),
                            ) {
                                let rel = e
                                    .get("rel")
                                    .and_then(Value::as_str)
                                    .unwrap_or("related")
                                    .to_string();
                                edges.push((src, rel, dst));
                            }
                        }
                    }
                }
            }
        }

        let mut triples: Vec<Value> = Vec::new();
        if let Ok(resp) = beliefs_res {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(arr) = val.get("triples").and_then(Value::as_array) {
                        triples = arr.clone();
                    }
                }
            }
        }

        (items_by_id, edges, triples)
    }

    pub async fn execute_verb(
        &self,
        verb: &VerbCall,
        default_brains: &[String],
    ) -> Result<(Vec<MemoryItem>, String), String> {
        let brains: Vec<String> = verb
            .attrs
            .get("brains")
            .map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| default_brains.to_vec());

        match verb.op.as_str() {
            "recall" => {
                let query = verb
                    .attrs
                    .get("query")
                    .map(String::as_str)
                    .unwrap_or("")
                    .trim();
                if query.is_empty() {
                    return Ok((Vec::new(), "Empty recall query".to_string()));
                }
                let regions: Option<Vec<String>> = verb.attrs.get("regions").map(|s| {
                    s.split(',')
                        .map(|x| x.trim().to_ascii_lowercase())
                        .filter(|x| !x.is_empty())
                        .collect()
                });
                let as_of = verb.attrs.get("as_of").map(String::as_str);
                let cands = self
                    .recall(query, &brains, regions.as_deref(), as_of, 4)
                    .await?;
                Ok((cands.into_iter().map(|c| c.item).collect(), String::new()))
            }
            "walk" => {
                let start_id: i64 = verb
                    .attrs
                    .get("id")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if start_id <= 0 {
                    return Ok((Vec::new(), "Missing valid memory id for walk".to_string()));
                }
                let hops: usize = verb
                    .attrs
                    .get("hops")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(2)
                    .clamp(1, 3);
                let rels: Vec<String> = verb
                    .attrs
                    .get("rels")
                    .map(|s| {
                        s.split(',')
                            .map(str::trim)
                            .filter(|x| !x.is_empty())
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();

                let target_brains = collect_target_brains(&brains);
                let mut found_graph = None;
                for tb in &target_brains {
                    let g = self.fetch_viewer_graph(tb.as_deref()).await;
                    if g.0.contains_key(&start_id) {
                        found_graph = Some(g);
                        break;
                    }
                    if found_graph.is_none() {
                        found_graph = Some(g);
                    }
                }
                let (items_by_id, edges, _) = found_graph.unwrap_or_default();
                let mut adj: HashMap<i64, Vec<(String, i64)>> = HashMap::new();
                for (s, r, d) in edges {
                    adj.entry(s).or_default().push((r.clone(), d));
                    adj.entry(d).or_default().push((r, s));
                }

                let mut visited: HashSet<i64> = HashSet::new();
                visited.insert(start_id);
                let mut queue: VecDeque<(i64, usize)> = VecDeque::new();
                queue.push_back((start_id, 0));
                let mut results: Vec<MemoryItem> = Vec::new();
                if let Some(start_item) = items_by_id.get(&start_id) {
                    results.push(start_item.clone());
                }

                while let Some((curr, depth)) = queue.pop_front() {
                    if depth >= hops {
                        continue;
                    }
                    if let Some(neighbors) = adj.get(&curr) {
                        for (rel, nxt) in neighbors {
                            if !rels.is_empty() && !rels.iter().any(|r| r == rel) {
                                continue;
                            }
                            if visited.insert(*nxt) {
                                if let Some(item) = items_by_id.get(nxt) {
                                    results.push(item.clone());
                                }
                                queue.push_back((*nxt, depth + 1));
                            }
                        }
                    }
                }
                results.truncate(6);
                Ok((results, String::new()))
            }
            "lineage" => {
                let target_id: i64 = verb
                    .attrs
                    .get("id")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if target_id <= 0 {
                    return Ok((Vec::new(), "Missing valid memory id for lineage".to_string()));
                }
                let target_brains = collect_target_brains(&brains);
                let mut found_items = HashMap::new();
                for tb in &target_brains {
                    let (items, _, _) = self.fetch_viewer_graph(tb.as_deref()).await;
                    if items.contains_key(&target_id) {
                        found_items = items;
                        break;
                    }
                    if found_items.is_empty() {
                        found_items = items;
                    }
                }
                let items_by_id = found_items;
                let mut chain = Vec::new();
                let mut seen = HashSet::new();
                let mut curr = Some(target_id);
                while let Some(cid) = curr {
                    if !seen.insert(cid) {
                        break;
                    }
                    if let Some(item) = items_by_id.get(&cid) {
                        let next_id = item.supersedes_id;
                        chain.push(item.clone());
                        curr = next_id;
                    } else {
                        break;
                    }
                }
                for item in items_by_id.values() {
                    if item.supersedes_id == Some(target_id) && seen.insert(item.id) {
                        chain.insert(0, item.clone());
                    }
                }
                chain.truncate(6);
                Ok((chain, String::new()))
            }
            "tensions" => {
                let topic = verb.attrs.get("topic").map(String::as_str).unwrap_or("");
                let target_brains = collect_target_brains(&brains);
                let mut matched: Vec<MemoryItem> = Vec::new();
                let mut seen_keys: HashSet<(String, i64)> = HashSet::new();
                let mut total_triples = 0usize;

                for tb in &target_brains {
                    let (items_by_id, _, triples) = self.fetch_viewer_graph(tb.as_deref()).await;
                    total_triples += triples.len();
                    for it in items_by_id.into_values() {
                        let topic_ok = topic.is_empty()
                            || it
                                .title
                                .to_ascii_lowercase()
                                .contains(&topic.to_ascii_lowercase())
                            || it
                                .content
                                .to_ascii_lowercase()
                                .contains(&topic.to_ascii_lowercase());
                        if topic_ok
                            && (it.anchor_changed
                                || it.supersedes_id.is_some()
                                || it.valid_until.is_some()
                                || it.region == "amygdala")
                            && seen_keys.insert((it.brain.clone(), it.id))
                        {
                            matched.push(it);
                        }
                    }
                }

                let note = if total_triples > 0 {
                    format!("{total_triples} belief triples inspected")
                } else {
                    String::new()
                };
                if matched.is_empty() && !topic.is_empty() {
                    let cands = self.recall(topic, &brains, None, None, 4).await?;
                    matched = cands.into_iter().map(|c| c.item).collect();
                }
                matched.truncate(5);
                Ok((matched, note))
            }
            "bridge" => {
                let concept = verb
                    .attrs
                    .get("concept")
                    .or_else(|| verb.attrs.get("query"))
                    .map(String::as_str)
                    .unwrap_or("")
                    .trim();
                if concept.is_empty() {
                    return Ok((Vec::new(), "Empty bridge concept".to_string()));
                }
                let cands = self.recall(concept, &brains, None, None, 6).await?;
                let mut by_brain: BTreeMap<String, Vec<MemoryItem>> = BTreeMap::new();
                for c in cands {
                    by_brain.entry(c.item.brain.clone()).or_default().push(c.item);
                }
                let mut picked = Vec::new();
                for (_b, list) in by_brain {
                    if let Some(first) = list.into_iter().next() {
                        picked.push(first);
                    }
                }
                let brain_names: BTreeSet<String> =
                    picked.iter().map(|i| i.brain.clone()).collect();
                let note = format!("Bridged {} brain(s)", brain_names.len());
                Ok((picked, note))
            }
            other => Ok((Vec::new(), format!("Unsupported verb: {other}"))),
        }
    }

    pub async fn top_linked_neighbor(&self, item_id: i64, brains: &[String]) -> Option<(String, String)> {
        let target_brains = collect_target_brains(brains);
        let res = tokio::time::timeout(Duration::from_millis(120), async {
            for tb in &target_brains {
                let (items, edges, _) = self.fetch_viewer_graph(tb.as_deref()).await;
                let mut best: Option<(usize, &str, String)> = None;
                for (src, rel, dst) in &edges {
                    let nb_id = if *src == item_id {
                        *dst
                    } else if *dst == item_id {
                        *src
                    } else {
                        continue;
                    };
                    if let Some(nb) = items.get(&nb_id) {
                        let (prio, label) = match rel.to_ascii_lowercase().as_str() {
                            "fixes" | "fixed_by" => (0, "linked fix"),
                            "caused_by" | "causes" => (1, "root cause"),
                            "contradicts" | "collides_at_limit" => (2, "conflicting rule"),
                            "caveat_for" | "incompatible_parameterization" => (3, "caveat"),
                            "supersedes" => (4, "updated rule"),
                            _ => (5, "linked note"),
                        };
                        if best.as_ref().map(|b| prio < b.0).unwrap_or(true) {
                            best = Some((prio, label, nb.title.clone()));
                        }
                    }
                }
                if let Some((_, label, title)) = best {
                    return Some((label.to_string(), title));
                }
            }
            None
        })
        .await;
        res.ok().flatten()
    }

    pub fn fire_telemetry(&self, event_type: &str, payload: Value) {
        if !self.enable_telemetry {
            return;
        }
        let client = self.client.clone();
        let url = format!("{}/v1/telemetry/event", self.server_url);
        let body = json!({
            "event": event_type,
            "source": "callosa",
            "payload": payload,
        });
        tokio::spawn(async move {
            let _ = client
                .post(url)
                .timeout(Duration::from_millis(300))
                .json(&body)
                .send()
                .await;
        });
    }
}

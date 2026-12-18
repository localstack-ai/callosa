use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryItem {
    pub id: i64,
    pub brain: String,
    pub region: String,
    pub title: String,
    pub content: String,
    pub trust_score: f64,
    pub stage: String,
    pub supersedes_id: Option<i64>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub anchor_changed: bool,
    pub tags: Vec<String>,
}

impl MemoryItem {
    pub fn epistemic_badge(&self) -> String {
        let stage_tag = match self.stage.as_str() {
            "graduated" => "graduated 3/3",
            "probationary" => "probationary 2/3",
            "candidate" => "candidate 1/3",
            "demoted" => "demoted",
            "quarantined" => "quarantined",
            other => other,
        };
        format!(
            "[{} {} trust={:.2}]",
            self.region, stage_tag, self.trust_score
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub item: MemoryItem,
    pub similarity: f64,
    pub raw_salience: f64,
    pub threshold: f64,
    pub normalized_ratio: f64,
}

impl Candidate {
    pub fn new(item: MemoryItem, similarity: f64) -> Self {
        Self {
            item,
            similarity,
            raw_salience: 0.0,
            threshold: 1.0,
            normalized_ratio: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateDecision {
    pub fire: bool,
    pub reason: String,
    pub winner: Option<Candidate>,
    pub evaluated_count: usize,
    pub scan_latency_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerbCall {
    pub op: String,
    pub attrs: BTreeMap<String, String>,
    pub raw_tag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitedMemory {
    pub id: i64,
    pub brain: String,
    pub region: String,
    pub badge: String,
    pub summary: String,
    pub channel: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingMemory {
    pub goal: String,
    pub mounted_brains: Vec<String>,
    pub entity_anchors: Vec<String>,
    pub cited_memories: Vec<CitedMemory>,
    pub open_tensions: Vec<String>,
    pub scratch: BTreeMap<String, String>,
}

impl WorkingMemory {
    pub fn from_prompt(prompt: &str, mounted_brains: &[String]) -> Self {
        let anchors = extract_entities(prompt, 6);
        let brains = if mounted_brains.is_empty() {
            vec!["core".to_string()]
        } else {
            mounted_brains.to_vec()
        };
        Self {
            goal: prompt.trim().chars().take(180).collect(),
            mounted_brains: brains,
            entity_anchors: anchors,
            cited_memories: Vec::new(),
            open_tensions: Vec::new(),
            scratch: BTreeMap::new(),
        }
    }

    pub fn cited_ids(&self) -> HashSet<i64> {
        self.cited_memories.iter().map(|c| c.id).collect()
    }

    pub fn record_memory(&mut self, item: &MemoryItem, channel: &str, max_anchors: usize) {
        if !self
            .cited_memories
            .iter()
            .any(|c| c.id == item.id && c.brain == item.brain)
        {
            self.cited_memories.push(CitedMemory {
                id: item.id,
                brain: item.brain.clone(),
                region: item.region.clone(),
                badge: item.epistemic_badge(),
                summary: item.title.chars().take(100).collect(),
                channel: channel.to_string(),
            });
        }
        if item.anchor_changed {
            let msg = format!("Item #{} ({}) has anchor_changed", item.id, item.title);
            if !self.open_tensions.contains(&msg) {
                self.open_tensions.push(msg);
            }
        }
        let source = format!("{} {}", item.title, item.tags.join(" "));
        for ent in extract_entities(&source, 2) {
            if !self
                .entity_anchors
                .iter()
                .any(|e| e.eq_ignore_ascii_case(&ent))
            {
                self.entity_anchors.insert(0, ent);
            }
        }
        self.entity_anchors.truncate(max_anchors.max(1));
    }

    pub fn apply_scratchpad(&mut self, action: &str, key: &str, value: &str) {
        if action.eq_ignore_ascii_case("clear") {
            self.scratch.remove(key);
            return;
        }
        self.scratch
            .insert(key.to_string(), value.chars().take(140).collect());
        for ent in extract_entities(value, 2) {
            if !self
                .entity_anchors
                .iter()
                .any(|e| e.eq_ignore_ascii_case(&ent))
            {
                self.entity_anchors.insert(0, ent);
            }
        }
        self.entity_anchors.truncate(6);
    }

    pub fn compact_json(&self, max_chars: usize) -> String {
        let recent_cited: Vec<&CitedMemory> = self
            .cited_memories
            .iter()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let recent_tensions: Vec<&String> = self
            .open_tensions
            .iter()
            .rev()
            .take(3)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let payload = serde_json::json!({
            "goal": self.goal.chars().take(140).collect::<String>(),
            "mounted_brains": self.mounted_brains,
            "entity_anchors": self.entity_anchors.iter().take(4).collect::<Vec<_>>(),
            "cited_memories": recent_cited,
            "open_tensions": recent_tensions,
            "scratch": self.scratch,
        });
        let raw = serde_json::to_string(&payload).unwrap_or_default();
        raw.chars().take(max_chars).collect()
    }
}

fn entity_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z][A-Za-z0-9_./:-]{2,}").expect("valid entity regex"))
}

fn hex_hash_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[0-9a-fA-F]{8,}$").expect("valid hex regex"))
}

fn is_stopword(low: &str) -> bool {
    matches!(
        low,
        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "into" | "when" | "where"
            | "what" | "which" | "while" | "have" | "will" | "your" | "about" | "without"
            | "using" | "before" | "after" | "make" | "sure" | "need" | "should" | "would"
            | "could" | "update" | "write" | "build" | "create" | "please" | "system" | "task"
            | "step" | "does" | "did" | "done" | "doing" | "exact" | "standard" | "verdict"
            | "note" | "notes" | "summary" | "overview" | "analysis" | "check" | "verified"
            | "model" | "paper" | "result" | "results" | "test" | "case" | "item" | "memory"
            | "fact" | "rule" | "warning" | "also" | "only" | "just" | "very" | "more"
            | "most" | "some" | "such" | "than" | "then" | "them" | "they" | "there"
            | "these" | "those" | "their" | "been" | "being" | "were" | "here" | "under"
            | "over" | "between" | "through" | "during" | "explain" | "compare"
    )
}

fn is_noisy_entity(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    if tok.matches('/').count() >= 2
        || low.starts_with("home/")
        || low.starts_with("tmp/")
        || low.starts_with("usr/")
        || low.starts_with("var/")
    {
        return true;
    }
    hex_hash_regex().is_match(tok)
}

fn entity_priority(tok: &str) -> (u8, usize) {
    let has_sep = tok.chars().any(|c| matches!(c, '_' | '-' | '/' | ':'));
    let has_digit = tok.chars().any(|c| c.is_ascii_digit());
    let is_acronym = tok.len() >= 2
        && tok
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .all(|c| c.is_ascii_uppercase())
        && tok.chars().any(|c| c.is_ascii_alphabetic());
    let has_upper_tail = tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
    let has_lower = tok.chars().any(|c| c.is_ascii_lowercase());
    if has_sep || has_digit {
        (3, tok.len())
    } else if is_acronym || (has_upper_tail && has_lower) {
        (2, tok.len())
    } else {
        (1, tok.len())
    }
}

pub fn extract_entities(text: &str, limit: usize) -> Vec<String> {
    if limit == 0 {
        return Vec::new();
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut scored: Vec<((u8, usize), isize, String)> = Vec::new();

    for (pos, m) in entity_regex().find_iter(text).enumerate() {
        let tok = m.as_str().trim_matches(|c| matches!(c, '.' | ':' | '/'));
        let low = tok.to_ascii_lowercase();
        if low.len() < 3 || is_stopword(&low) || seen.contains(&low) || is_noisy_entity(tok) {
            continue;
        }
        seen.insert(low);
        scored.push((entity_priority(tok), -(pos as isize), tok.to_string()));
    }

    scored.sort_by(|a, b| b.cmp(a));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, _, tok)| tok)
        .collect()
}

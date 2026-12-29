use crate::cognitive::models::{Candidate, MemoryItem, VerbCall};
use crate::discovery::LociraBrain;
use futures::stream::{FuturesUnordered, StreamExt};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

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

const DOMAIN_FAMILIES: &[(&[&str], &[&str])] = &[
    (
        &["health", "medicine", "medical", "clinical", "wellness"],
        &[
            "wbc", "white blood", "blood", "neutrophil", "neutropenia", "leukopenia",
            "immune", "immunomodulator", "herb", "herbal", "supplement", "vitamin",
            "mineral", "dosage", "dose", "symptom", "diagnosis", "doctor",
            "rheumatologist", "rheumatology", "medication", "prescription", "mychart",
            "immunization", "vaccine", "inflammation", "sleep", "fatigue", "pain",
            "gut", "microbiome", "tincture", "extract", "astragalus", "turmeric",
            "curcumin", "piperine", "berberine", "valerian", "elderberry", "garlic",
            "zinc", "folate", "b12", "kevzara", "sarilumab", "autoimmune", "arthritis",
            "cholesterol", "glucose", "glycemic", "thyroid", "bioavailability",
            "clinical", "rct", "trial", "patient", "remedy", "natural", "medicine",
            "health",
        ],
    ),
    (
        &["food", "culinary", "chef", "dietitian", "recipe", "nutrition"],
        &[
            "steak", "ribeye", "chicken", "beef", "pork", "fish", "salmon", "egg",
            "sear", "reverse-sear", "roast", "bake", "braise", "boil", "simmer", "fry",
            "grill", "smoke", "sous vide", "carryover", "pull temp", "brine",
            "pre-salt", "salting", "marinade", "sauce", "salsa", "salt", "sodium",
            "seasoning", "spice", "ferment", "sourdough", "dough", "yeast", "flour",
            "butter", "emulsion", "protein", "calorie", "meal", "prep", "kitchen",
            "skillet", "oven", "recipe", "cook", "cooking", "food", "nutrition", "diet",
            "flavor", "meat", "pasta", "broth", "stock",
        ],
    ),
    (
        &["coding", "code", "debug", "software", "programming"],
        &[
            "python", "rust", "cargo", "javascript", "typescript", "node", "golang",
            "cpp", "java", "bash", "shell", "linux", "docker", "git", "github", "sql",
            "sqlite", "postgres", "redis", "http", "https", "api", "rest", "graphql",
            "json", "yaml", "toml", "regex", "async", "asyncio", "await", "tokio",
            "event loop", "mutex", "thread", "reactor", "deadlock", "compiler",
            "borrow", "lifetime", "pytest", "unittest", "exception", "traceback",
            "segfault", "function", "struct", "module", "package", "import", "server",
            "proxy", "endpoint", "jwt", "oauth", "token", "auth", "database", "schema",
            "migration", "script", "cli", "bug", "debug", "refactor", "onnx", "vllm",
            "gguf", "cuda", "rocm",
        ],
    ),
    (
        &["frontend", "ui", "css", "tailwind", "html", "design", "accessibility"],
        &[
            "html", "css", "tailwind", "react", "vue", "svelte", "nextjs", "dom",
            "flexbox", "grid", "layout", "responsive", "viewport", "modal", "button",
            "navbar", "sidebar", "dark mode", "theme", "typography", "font",
            "animation", "svg", "canvas", "aria", "wcag", "accessibility", "ux", "ui",
            "component", "browser", "safari", "chrome", "webkit", "padding", "margin",
        ],
    ),
    (
        &["cad", "cadquery", "opencascade", "occt", "step", "stl"],
        &[
            "cad", "cadquery", "opencascade", "occt", "brep", "step", "stl", "iges",
            "extrude", "fillet", "chamfer", "loft", "sweep", "revolve", "boolean",
            "shell", "workplane", "sketch", "wire", "solid", "assembly", "mesh",
            "mold", "cavity", "cavityx", "gate", "runner", "sprue", "draft angle",
            "parting line", "undercut",
        ],
    ),
    (
        &["machining", "cnc", "g-code", "gcode", "carbide", "toolmak"],
        &[
            "cnc", "fanuc", "gcode", "g-code", "mill", "lathe", "spindle", "rpm",
            "feed", "feedrate", "sfm", "chipload", "endmill", "insert", "carbide",
            "hss", "coolant", "fixture", "vise", "workholding", "offset", "g43", "g49",
            "g53", "g54", "g28", "g90", "g91", "m06", "m03", "m05", "tool change",
            "retract", "work-hardening", "chatter", "deflection", "aluminum", "6061",
            "stainless", "304", "steel", "titanium", "tap", "bore", "ream", "drill",
        ],
    ),
    (
        &["3dprint", "3d print", "additive", "dfm", "fdm", "sla", "sls"],
        &[
            "3d print", "printer", "fdm", "sla", "sls", "pla", "petg", "abs", "asa",
            "tpu", "nylon", "resin", "nozzle", "extruder", "layer height", "infill",
            "overhang", "support", "bed adhesion", "warping", "stringing",
            "retraction", "marlin", "klipper", "slicer", "prusa", "bambu",
            "injection mold", "wall thickness", "snap fit", "clearance", "dfm",
            "shrinkage",
        ],
    ),
    (
        &["electronic", "arduino", "esp32", "kicad", "embedded", "pcb"],
        &[
            "arduino", "esp32", "stm32", "rp2040", "raspberry pi", "gpio", "i2c",
            "spi", "uart", "pwm", "adc", "dac", "mosfet", "bjt", "transistor",
            "resistor", "capacitor", "inductor", "diode", "led", "regulator", "buck",
            "boost", "ldo", "voltage", "current", "ohm", "watt", "pcb", "kicad",
            "schematic", "ground plane", "decoupling", "solder", "oscilloscope",
            "multimeter", "sensor", "servo", "stepper", "lipo", "bms", "pull-up",
            "firmware",
        ],
    ),
    (
        &["chemistry", "stoichiometry", "molecular", "synthesis", "chemical"],
        &[
            "molecule", "molar", "molarity", "mole", "stoichiometry", "reaction",
            "reagent", "solvent", "acid", "base", "ph", "pka", "buffer", "titration",
            "oxidation", "reduction", "redox", "catalyst", "precipitate",
            "distillation", "chromatography", "smiles", "inchi", "iupac", "enthalpy",
            "entropy", "gibbs", "equilibrium", "kinetics", "polymer", "organic",
            "inorganic", "msds", "sds", "fume hood", "exothermic", "bleach", "ammonia",
            "peroxide", "ethanol", "acetone",
        ],
    ),
    (
        &["ham", "rf", "antenna", "amateur radio", "nec-2", "fcc"],
        &[
            "ham", "amateur radio", "rf", "antenna", "dipole", "yagi", "vertical",
            "swr", "vswr", "impedance", "balun", "unun", "coax", "rg58", "rg213",
            "lmr400", "feedline", "smith chart", "matching network", "nec2", "nec-2",
            "mhz", "ghz", "khz", "vhf", "uhf", "hf", "20m", "40m", "2m", "70cm",
            "dbi", "dbd", "dbm", "transceiver", "repeater", "cw", "ssb", "ft8", "fcc",
            "part 97", "callsign", "ionosphere", "ferrite",
        ],
    ),
    (
        &["finance", "financial", "budget", "tax", "invest", "accounting"],
        &[
            "finance", "budget", "tax", "ira", "401k", "roth", "stock", "etf", "bond",
            "dividend", "portfolio", "mortgage", "loan", "apr", "interest rate",
            "inflation", "credit", "bank", "expense", "income", "salary", "invoice",
            "accounting", "capital gains", "deduction", "retirement", "cash flow",
            "investment", "roi",
        ],
    ),
    (
        &["quantum", "spacetime", "cosmology", "holographic", "physics"],
        &[
            "quantum", "entanglement", "spacetime", "holographic", "ads/cft", "cft",
            "black hole", "hawking", "bekenstein", "ryu-takayanagi", "tensor network",
            "mera", "qubit", "hilbert", "hamiltonian", "lagrangian", "metric",
            "geodesic", "einstein", "relativity", "gravity", "cosmology",
            "decoherence", "wavefunction", "schrodinger", "dirac", "feynman", "gauge",
            "renormalization", "qft",
        ],
    ),
    (
        &["stochastic", "calculus", "sde", "ito", "stratonovich"],
        &[
            "stochastic", "ito", "itô", "stratonovich", "sde", "brownian", "wiener",
            "martingale", "fokker-planck", "kolmogorov", "euler-maruyama", "milstein",
            "langevin", "ornstein-uhlenbeck", "girsanov", "feynman-kac",
            "quadratic variation", "markov", "singular limit", "colored noise",
            "white noise", "sigma-algebra", "filtration",
        ],
    ),
];

fn tokenize_routing_text(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    for seg in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let low = seg.to_ascii_lowercase();
        if !low.is_empty() {
            out.insert(low);
        }
    }
    for seg in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        if seg.contains('-') {
            let low = seg.to_ascii_lowercase();
            if !low.is_empty() {
                out.insert(low);
            }
        }
    }
    out
}

fn is_core_brain_id(id: &str, meta: Option<&LociraBrain>) -> bool {
    id.eq_ignore_ascii_case("core") || meta.map(|m| m.is_default).unwrap_or(false)
}

pub fn select_brains_for_recall(
    routing_text: &str,
    named_brains: &[String],
    catalog: &[LociraBrain],
    sticky_brains: &[String],
    max_brains: usize,
) -> Vec<String> {
    let max_k = max_brains.max(1);
    if named_brains.len() <= max_k {
        return named_brains.to_vec();
    }

    let meta_map: HashMap<&str, &LociraBrain> = catalog
        .iter()
        .map(|b| (b.id.as_str(), b))
        .collect();

    let mut selected: Vec<String> = Vec::with_capacity(max_k);
    let mut seen: HashSet<String> = HashSet::new();

    // Always include core / default brain so personal history & project notes are searchable.
    for b in named_brains {
        let meta = meta_map.get(b.as_str()).copied();
        if is_core_brain_id(b, meta) && selected.len() < max_k && seen.insert(b.clone()) {
            selected.push(b.clone());
        }
    }

    // Retain up to 2 sticky brains from earlier strong hits in this turn.
    let mut sticky_added = 0usize;
    for sb in sticky_brains {
        if selected.len() >= max_k || sticky_added >= 2 {
            break;
        }
        if named_brains.iter().any(|b| b == sb) && seen.insert(sb.clone()) {
            selected.push(sb.clone());
            sticky_added += 1;
        }
    }

    let low = routing_text.to_ascii_lowercase();
    let tokens = tokenize_routing_text(routing_text);

    let mut scored: Vec<(f64, bool, usize, String)> = Vec::new();
    for (idx, b_id) in named_brains.iter().enumerate() {
        if seen.contains(b_id) {
            continue;
        }
        let meta = meta_map.get(b_id.as_str()).copied();
        let id_low = b_id.to_ascii_lowercase();
        let name_low = meta.map(|m| m.name.to_ascii_lowercase()).unwrap_or_default();
        let domain_low = meta.map(|m| m.domain.to_ascii_lowercase()).unwrap_or_default();
        let desc_low = meta
            .map(|m| m.description.to_ascii_lowercase())
            .unwrap_or_default();
        let item_count = meta.map(|m| m.item_count).unwrap_or(0);

        let mut score = 0.0_f64;

        // Full brain ID or multi-word name substring match.
        if id_low.len() >= 3 && low.contains(&id_low) {
            score += 6.0;
        }
        if name_low.contains(' ') && name_low.len() >= 4 && low.contains(&name_low) {
            score += 6.0;
        }

        // Direct metadata token overlap (id/name/domain = +4.0, description = +2.0).
        let primary_meta = format!("{id_low} {name_low} {domain_low}");
        let mut primary_hits = HashSet::new();
        for tok in tokenize_routing_text(&primary_meta) {
            if tok.len() >= 3 && !is_lexical_stopword(&tok) && tokens.contains(&tok) && primary_hits.insert(tok) {
                score += 4.0;
            }
        }
        let mut desc_hits = HashSet::new();
        for tok in tokenize_routing_text(&desc_low) {
            if tok.len() >= 3
                && !is_lexical_stopword(&tok)
                && !primary_hits.contains(&tok)
                && tokens.contains(&tok)
                && desc_hits.insert(tok)
            {
                score += 2.0;
            }
        }

        // Domain family expansion table (exact token match for single words; substring for phrases).
        let meta_blob = format!("{id_low} {name_low} {domain_low} {desc_low}");
        for (triggers, terms) in DOMAIN_FAMILIES {
            if !triggers.iter().any(|tr| meta_blob.contains(tr)) {
                continue;
            }
            for term in *terms {
                let is_phrase = term.contains(' ') || term.contains('-') || term.contains('/');
                let matched = if is_phrase {
                    low.contains(term)
                } else {
                    tokens.contains(*term)
                };
                if matched {
                    score += if is_phrase { 3.5 } else { 2.5 };
                }
            }
        }

        scored.push((score, item_count > 0, idx, b_id.clone()));
    }

    scored.sort_by(|a, b| {
        let a_pos = a.0 > 0.0;
        let b_pos = b.0 > 0.0;
        b_pos
            .cmp(&a_pos)
            .then_with(|| b.0.total_cmp(&a.0))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let has_positive_match = scored.first().map(|x| x.0 > 0.0).unwrap_or(false);
    if has_positive_match {
        for (score, _, _, b_id) in scored {
            if score <= 0.0 || selected.len() >= max_k {
                break;
            }
            if seen.insert(b_id.clone()) {
                selected.push(b_id);
            }
        }
        return selected;
    }

    // Zero domain keyword matches: check personal-history cues first.
    let personal_cues = [
        "what did i",
        "did i do",
        "worked on",
        "my recent",
        "yesterday",
        "last week",
        "remember",
        "my project",
        "about me",
        "my notes",
    ];
    if personal_cues.iter().any(|cue| low.contains(cue)) {
        let mut private_added = 0usize;
        let personal_cap = max_k.min(3);
        for b_id in named_brains {
            if selected.len() >= personal_cap || private_added >= 2 {
                break;
            }
            if seen.contains(b_id) {
                continue;
            }
            let meta = meta_map.get(b_id.as_str()).copied();
            let is_small_personal = meta
                .map(|m| {
                    m.description.to_ascii_lowercase().contains("private")
                        || (m.item_count > 0 && m.item_count <= 200)
                })
                .unwrap_or(false);
            if is_small_personal && seen.insert(b_id.clone()) {
                selected.push(b_id.clone());
                private_added += 1;
            }
        }
        return selected;
    }

    // Generic fallback with zero domain signal: pad up to max_k with non-empty mounted brains.
    for b_id in named_brains {
        if selected.len() >= max_k {
            break;
        }
        if seen.contains(b_id) {
            continue;
        }
        let non_empty = meta_map
            .get(b_id.as_str())
            .map(|m| m.item_count > 0)
            .unwrap_or(true);
        if non_empty && seen.insert(b_id.clone()) {
            selected.push(b_id.clone());
        }
    }

    selected
}

#[derive(Clone)]
pub struct LociraClient {
    client: reqwest::Client,
    server_url: String,
    enable_telemetry: bool,
    brain_catalog: Arc<Vec<LociraBrain>>,
}

impl LociraClient {
    pub fn new(client: reqwest::Client, server_url: String, enable_telemetry: bool) -> Self {
        Self {
            client,
            server_url: server_url.trim_end_matches('/').to_string(),
            enable_telemetry,
            brain_catalog: Arc::new(Vec::new()),
        }
    }

    pub fn with_brain_catalog(mut self, catalog: Vec<LociraBrain>) -> Self {
        self.brain_catalog = Arc::new(catalog);
        self
    }

    pub async fn recall(
        &self,
        query: &str,
        brains: &[String],
        regions: Option<&[String]>,
        as_of: Option<&str>,
        top_k: usize,
    ) -> Result<Vec<Candidate>, String> {
        self.recall_with_context(query, query, brains, &[], regions, as_of, top_k)
            .await
            .map(|(cands, _)| cands)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn recall_with_context(
        &self,
        query: &str,
        routing_context: &str,
        brains: &[String],
        sticky_brains: &[String],
        regions: Option<&[String]>,
        as_of: Option<&str>,
        top_k: usize,
    ) -> Result<(Vec<Candidate>, Vec<String>), String> {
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
            return Ok((cands, layers));
        }

        let routed_brains = select_brains_for_recall(
            routing_context,
            &named_brains,
            &self.brain_catalog,
            sticky_brains,
            4,
        );

        let mut futs = FuturesUnordered::new();
        for b_id in &routed_brains {
            futs.push(self.recall_single(query, &payload, regions, Some(b_id.as_str()), None));
        }
        if !core_layers.is_empty() {
            futs.push(self.recall_single(query, &payload, regions, None, Some(&core_layers)));
        }

        let soft_deadline = Instant::now() + Duration::from_millis(850);
        let mut merged: Vec<Candidate> = Vec::new();
        let mut seen: HashSet<(String, i64)> = HashSet::new();
        let mut last_err: Option<String> = None;
        let mut any_ok = false;
        let mut brief_id = "callosa".to_string();

        loop {
            let remaining = soft_deadline.saturating_duration_since(Instant::now());
            if any_ok && remaining.is_zero() {
                break;
            }
            let next_res = if any_ok {
                match tokio::time::timeout(remaining, futs.next()).await {
                    Ok(Some(res)) => res,
                    Ok(None) => break,
                    Err(_) => break,
                }
            } else {
                match futs.next().await {
                    Some(res) => res,
                    None => break,
                }
            };
            match next_res {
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

        drop(futs);

        if !any_ok {
            return Err(last_err.unwrap_or_else(|| "Locira recall failed".to_string()));
        }

        merged.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        merged.truncate(top_k);
        self.fire_telemetry(
            "recall_start",
            json!({"recall_id": brief_id, "query": query.chars().take(80).collect::<String>(), "hits": merged.len(), "routed_brains": routed_brains}),
        );
        Ok((merged, routed_brains))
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
            .timeout(Duration::from_millis(1100))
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

    pub async fn top_linked_neighbor_with_id(
        &self,
        item_id: i64,
        brains: &[String],
    ) -> Option<(String, String, i64)> {
        let target_brains = collect_target_brains(brains);
        let res = tokio::time::timeout(Duration::from_millis(120), async {
            for tb in &target_brains {
                let (items, edges, _) = self.fetch_viewer_graph(tb.as_deref()).await;
                if !items.contains_key(&item_id) {
                    continue;
                }
                let mut best: Option<(usize, &str, String, i64)> = None;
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
                            best = Some((prio, label, nb.title.clone(), nb_id));
                        }
                    }
                }
                if let Some((_, label, title, nb_id)) = best {
                    return Some((label.to_string(), title, nb_id));
                }
            }
            None
        })
        .await;
        res.ok().flatten()
    }

    pub async fn top_linked_neighbor(&self, item_id: i64, brains: &[String]) -> Option<(String, String)> {
        self.top_linked_neighbor_with_id(item_id, brains)
            .await
            .map(|(label, title, _)| (label, title))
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

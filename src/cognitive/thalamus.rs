use crate::cognitive::models::{Candidate, GateDecision};
use crate::config::ThalamusConfig;
use flate2::read::DeflateDecoder;
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokenizers::{Tokenizer, TruncationParams};

pub fn action_name(label: usize) -> &'static str {
    match label {
        0 => "SKIP_IRRELEVANT",
        1 => "SKIP_COMPLIANT_OR_REDUNDANT",
        2 => "INJECT_NOW",
        _ => "SKIP_IRRELEVANT",
    }
}

fn boilerplate_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:TRIGGER|FAILURE|FIX|VERIFY|CAUSE|SYMPTOM|RULE)\s*:|#\d+\b")
            .expect("valid boilerplate regex")
    })
}

fn ws_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").expect("valid ws regex"))
}

fn normalize_ws(s: &str, max_chars: usize) -> String {
    let collapsed = ws_regex().replace_all(s.trim(), " ");
    if collapsed.chars().count() <= max_chars {
        collapsed.into_owned()
    } else {
        collapsed.chars().take(max_chars).collect()
    }
}

pub fn format_tier1_input(
    task_goal: &str,
    clause: &str,
    region: &str,
    title: &str,
    content: &str,
) -> String {
    let tg = normalize_ws(task_goal, 240);
    let th = normalize_ws(clause, 450);
    let ti = normalize_ws(title, 160);
    let co = normalize_ws(content, 700);
    format!("TASK: {tg} | THINK: {th} [SEP] MEM ({region}): {ti} — {co}")
}

pub fn format_tier2_prompt(
    task_goal: &str,
    clause: &str,
    region: &str,
    title: &str,
    content: &str,
) -> String {
    let tg = normalize_ws(task_goal, 240);
    let th = normalize_ws(clause, 450);
    let ti = normalize_ws(title, 160);
    let co = normalize_ws(content, 700);
    format!(
        "You are Callosa Tier 2 Thalamus. Emit EXACTLY ONE line:\n\
         - SKIP\n\
         - INJECT: <one conversational first-person sentence <= 35 tokens grounded in THINK, no IDs or TRIGGER/FIX labels>\n\
         - WRAP_UP: <one concise nudge <= 25 tokens to stop overthinking and execute/verify>\n\n\
         TASK: {tg}\n\
         THINK: {th}\n\
         MEM ({region}): {ti} — {co}\n\
         DECISION:\n"
    )
}

fn softmax3(logits: &[f32], temp: f64) -> [f64; 3] {
    let t = temp.max(1e-4);
    let mut scaled = [0.0_f64; 3];
    for i in 0..3 {
        scaled[i] = logits.get(i).copied().unwrap_or(0.0) as f64 / t;
    }
    let m = scaled[0].max(scaled[1]).max(scaled[2]);
    let mut exps = [0.0_f64; 3];
    let mut sum = 0.0_f64;
    for i in 0..3 {
        let e = (scaled[i] - m).max(-60.0).exp();
        exps[i] = e;
        sum += e;
    }
    if sum <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    [exps[0] / sum, exps[1] / sum, exps[2] / sum]
}

fn sigmoid_scalar(x: f64, temp: f64) -> f64 {
    let t = temp.max(1e-4);
    let z = (x / t).clamp(-40.0, 40.0);
    1.0 / (1.0 + (-z).exp())
}

fn is_skip_env(tok: &str) -> bool {
    matches!(
        tok,
        "TRIGGER" | "FAILURE" | "FIX" | "VERIFY" | "CAUSE" | "SYMPTOM" | "RULE" | "CHECK"
            | "LESSON" | "SOLUTION" | "HTTP" | "JSON" | "API" | "SQL" | "CPU" | "GPU" | "RAM"
            | "UTC" | "OK" | "ID" | "PID" | "EOF" | "NULL" | "NOT" | "AND" | "WHERE" | "FROM"
            | "SELECT" | "GROUP" | "ORDER" | "DELETE" | "INSERT" | "UPDATE" | "ON" | "OFF"
            | "TRUE" | "FALSE" | "SKIP" | "INJECT" | "WRAP" | "WRAP_UP" | "SDK" | "CLI" | "URL"
            | "URI" | "SHA" | "HMAC" | "UTF" | "ASCII" | "TLS" | "SSL" | "SSH" | "CGI" | "HTML"
            | "XML" | "CSV" | "YAML" | "TOML"
    )
}

pub fn extract_critical_literals(text: &str) -> Vec<String> {
    static RE_HEX: OnceLock<Regex> = OnceLock::new();
    static RE_HDR: OnceLock<Regex> = OnceLock::new();
    static RE_LIST: OnceLock<Regex> = OnceLock::new();
    static RE_PORT: OnceLock<Regex> = OnceLock::new();
    static RE_PATH: OnceLock<Regex> = OnceLock::new();
    static RE_STRUCT: OnceLock<Regex> = OnceLock::new();
    static RE_ENV: OnceLock<Regex> = OnceLock::new();
    static RE_BT: OnceLock<Regex> = OnceLock::new();

    let re_hex = RE_HEX.get_or_init(|| Regex::new(r"\b0x[0-9a-fA-F]{2,}\b").unwrap());
    let re_hdr = RE_HDR
        .get_or_init(|| Regex::new(r"\bX-[A-Za-z0-9-]{3,}(?:\s*:\s*[A-Za-z0-9._-]+)?").unwrap());
    let re_list = RE_LIST.get_or_init(|| Regex::new(r"\[\s*\d+(?:\s*,\s*\d+){1,6}\s*\]").unwrap());
    let re_port = RE_PORT.get_or_init(|| Regex::new(r"(?i)\bport\s+(\d{2,5})\b").unwrap());
    let re_path =
        RE_PATH.get_or_init(|| Regex::new(r"/(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]+").unwrap());
    let re_struct =
        RE_STRUCT.get_or_init(|| Regex::new(r"'<[A-Za-z0-9]+>'|\x22<[A-Za-z0-9]+>\x22").unwrap());
    let re_env = RE_ENV
        .get_or_init(|| Regex::new(r"\b[A-Z][A-Z0-9_]{2,}(?:=[A-Za-z0-9_.:/-]+)?\b").unwrap());
    let re_bt = RE_BT.get_or_init(|| Regex::new(r"`([^`\n]{2,64})`").unwrap());

    let mut found = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |raw: &str| {
        let clean = raw
            .trim()
            .trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '\'' | '"'));
        if clean.len() < 2 {
            return;
        }
        let key = clean.to_ascii_lowercase();
        if seen.insert(key) {
            found.push(clean.to_string());
        }
    };

    for m in re_hex.find_iter(text) {
        push(m.as_str());
    }
    for m in re_hdr.find_iter(text) {
        push(m.as_str());
    }
    for m in re_list.find_iter(text) {
        push(m.as_str());
    }
    for cap in re_port.captures_iter(text) {
        if let Some(p) = cap.get(1) {
            push(p.as_str());
        }
    }
    for m in re_path.find_iter(text) {
        let start = m.start();
        let preceded_by_ident = if start > 0 {
            let prev = text[..start].chars().next_back().unwrap_or(' ');
            prev.is_ascii_alphanumeric() || prev == '_'
        } else {
            false
        };
        let p = m.as_str();
        if !preceded_by_ident && !p.starts_with("//") && p.len() >= 6 {
            push(p);
        }
    }
    for m in re_struct.find_iter(text) {
        push(m.as_str().trim_matches(|c| c == '\'' || c == '"'));
    }
    for m in re_env.find_iter(text) {
        let tok = m.as_str();
        let base = tok.split('=').next().unwrap_or("");
        if is_skip_env(base) && !tok.contains('=') {
            continue;
        }
        if base.len() >= 3 {
            push(tok);
        }
    }
    for cap in re_bt.captures_iter(text) {
        if let Some(bt_m) = cap.get(1) {
            let bt = bt_m.as_str().trim();
            if bt.chars().any(|c| {
                matches!(
                    c,
                    '=' | '_' | '/' | '-' | ':' | '<' | '>' | '(' | '['
                )
            }) && bt.split_whitespace().count() <= 4
            {
                push(bt);
            }
        }
    }
    found.truncate(10);
    found
}

pub fn check_literal_preservation(title: &str, content: &str, whisper: &str) -> (bool, Vec<String>) {
    static RE_FIX: OnceLock<Regex> = OnceLock::new();
    let re_fix =
        RE_FIX.get_or_init(|| Regex::new(r"(?is)\b(?:FIX|SOLUTION|RULE)\s*:(.*)").unwrap());
    let src = format!("{title} {content}");
    let check_src = re_fix
        .captures(&src)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str())
        .unwrap_or(&src);
    let literals = extract_critical_literals(check_src);
    if literals.is_empty() {
        return (true, Vec::new());
    }
    let w_low = whisper.to_ascii_lowercase();
    let w_norm: String = w_low.chars().filter(|c| !c.is_whitespace()).collect();
    let mut missing = Vec::new();
    for lit in literals {
        let l_low = lit.to_ascii_lowercase();
        let l_norm: String = l_low.chars().filter(|c| !c.is_whitespace()).collect();
        if w_low.contains(&l_low) || w_norm.contains(&l_norm) {
            continue;
        }
        missing.push(lit);
    }
    (missing.is_empty(), missing)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier2Parsed {
    Skip,
    Inject(String),
    WrapUp(String),
    RejectedBoilerplate,
    Other,
}

impl Tier2Parsed {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Skip => "SKIP",
            Self::Inject(_) => "INJECT",
            Self::WrapUp(_) => "WRAP_UP",
            Self::RejectedBoilerplate => "REJECTED_BOILERPLATE",
            Self::Other => "OTHER",
        }
    }
}

pub fn parse_tier2_output(raw: &str) -> Tier2Parsed {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|ln| !ln.is_empty())
        .unwrap_or("");
    if first_line.is_empty() {
        return Tier2Parsed::Other;
    }
    let up = first_line.to_ascii_uppercase();
    if up == "SKIP" || up.starts_with("SKIP ") {
        return Tier2Parsed::Skip;
    }
    if let Some(rest) = first_line.strip_prefix("INJECT:") {
        let msg = rest
            .trim()
            .trim_matches(|c: char| matches!(c, '"' | '\'' | ' '))
            .to_string();
        if msg.is_empty() || boilerplate_regex().is_match(&msg) || msg.split_whitespace().count() > 40
        {
            return Tier2Parsed::RejectedBoilerplate;
        }
        return Tier2Parsed::Inject(msg);
    }
    if let Some(rest) = first_line.strip_prefix("WRAP_UP:") {
        let msg = rest
            .trim()
            .trim_matches(|c: char| matches!(c, '"' | '\'' | ' '))
            .to_string();
        if msg.is_empty() || boilerplate_regex().is_match(&msg) || msg.split_whitespace().count() > 30
        {
            return Tier2Parsed::RejectedBoilerplate;
        }
        return Tier2Parsed::WrapUp(msg);
    }
    Tier2Parsed::Other
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Tier2FirstTokProbs {
    pub p_skip: f64,
    pub p_inject: f64,
    pub p_wrap_up: f64,
}

pub fn extract_tier2_first_tok_probs(cp_list: &[Value]) -> Tier2FirstTokProbs {
    let Some(first) = cp_list.first() else {
        return Tier2FirstTokProbs::default();
    };
    let entries = first
        .get("top_logprobs")
        .or_else(|| first.get("top_probs"))
        .or_else(|| first.get("probs"))
        .and_then(Value::as_array);
    let Some(entries) = entries else {
        return Tier2FirstTokProbs::default();
    };
    let mut p_skip = 0.0_f64;
    let mut p_inj = 0.0_f64;
    let mut p_wrap = 0.0_f64;
    for e in entries {
        let tok = e
            .get("token")
            .or_else(|| e.get("tok_str"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let prob = if let Some(p) = e.get("prob").and_then(Value::as_f64) {
            p
        } else if let Some(lp) = e.get("logprob").and_then(Value::as_f64) {
            lp.max(-50.0).exp()
        } else {
            0.0
        };
        let u = tok.trim().to_ascii_uppercase();
        if tok == "SKIP" || u == "SKIP" {
            p_skip += prob;
        } else if tok == "IN" || matches!(u.as_str(), "IN" | "INJECT" | "INJ" | "INJE" | "INJECT:") {
            p_inj += prob;
        } else if tok == "WR" || matches!(u.as_str(), "WR" | "WRAP" | "WRAP_") {
            p_wrap += prob;
        }
    }
    Tier2FirstTokProbs {
        p_skip: (p_skip * 1e6).round() / 1e6,
        p_inject: (p_inj * 1e6).round() / 1e6,
        p_wrap_up: (p_wrap * 1e6).round() / 1e6,
    }
}

#[derive(Debug, Clone)]
pub struct ThalamusScore {
    pub candidate: Candidate,
    pub action_probs: [f64; 3],
    pub action_label: usize,
    pub loop_prob: f64,
    pub loop_flag: bool,
    pub latency_ms: f64,
}

impl ThalamusScore {
    pub fn p_inject(&self) -> f64 {
        self.action_probs[2]
    }
}

#[derive(Debug, Clone)]
pub struct ThalamusDecision {
    pub mode: String,
    pub fire: bool,
    pub reason: String,
    pub winner: Option<Candidate>,
    pub top_score: Option<ThalamusScore>,
    pub distilled_whisper: Option<String>,
    pub wrap_up_nudge: Option<String>,
    pub tier2_decision: Option<String>,
    pub loop_streak: usize,
    pub total_latency_ms: f64,
    pub fallback_used: bool,
    pub literal_fallback_used: bool,
    pub missing_literals: Vec<String>,
    pub error: Option<String>,
}

impl ThalamusDecision {
    pub fn to_telemetry(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("thalamus_mode".to_string(), json!(self.mode));
        obj.insert("thalamus_fire".to_string(), json!(self.fire));
        obj.insert("thalamus_reason".to_string(), json!(self.reason));
        obj.insert(
            "thalamus_latency_ms".to_string(),
            json!((self.total_latency_ms * 1000.0).round() / 1000.0),
        );
        obj.insert("thalamus_loop_streak".to_string(), json!(self.loop_streak));
        obj.insert("thalamus_fallback".to_string(), json!(self.fallback_used));
        if let Some(ref s) = self.top_score {
            obj.insert("thalamus_action".to_string(), json!(action_name(s.action_label)));
            obj.insert(
                "thalamus_p_irrel".to_string(),
                json!((s.action_probs[0] * 10000.0).round() / 10000.0),
            );
            obj.insert(
                "thalamus_p_compliant".to_string(),
                json!((s.action_probs[1] * 10000.0).round() / 10000.0),
            );
            obj.insert(
                "thalamus_p_inject".to_string(),
                json!((s.action_probs[2] * 10000.0).round() / 10000.0),
            );
            obj.insert(
                "thalamus_loop_prob".to_string(),
                json!((s.loop_prob * 10000.0).round() / 10000.0),
            );
            obj.insert("thalamus_top_id".to_string(), json!(s.candidate.item.id));
            obj.insert(
                "thalamus_top_brain".to_string(),
                json!(s.candidate.item.brain),
            );
        }
        if let Some(ref d) = self.tier2_decision {
            obj.insert("thalamus_t2_decision".to_string(), json!(d));
        }
        if let Some(ref w) = self.distilled_whisper {
            obj.insert(
                "thalamus_whisper_len_words".to_string(),
                json!(w.split_whitespace().count()),
            );
        }
        if let Some(ref n) = self.wrap_up_nudge {
            obj.insert("thalamus_wrap_up".to_string(), json!(n));
        }
        if self.literal_fallback_used {
            obj.insert("thalamus_literal_fallback".to_string(), json!(true));
        }
        if !self.missing_literals.is_empty() {
            obj.insert(
                "thalamus_missing_literals".to_string(),
                json!(self.missing_literals),
            );
        }
        if let Some(ref e) = self.error {
            obj.insert(
                "thalamus_error".to_string(),
                json!(e.chars().take(160).collect::<String>()),
            );
        }
        Value::Object(obj)
    }
}

#[derive(Debug, Default, Clone)]
pub struct ThalamusTurnState {
    pub loop_streak: usize,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let slice = buf
        .get(off..off + 2)
        .ok_or_else(|| "truncated zip u16".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| "truncated zip u32".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Pure-Rust ZIP extractor supporting stored (0) and deflate (8) methods via flate2.
fn extract_zip_to_dir(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let data = fs::read(zip_path)
        .map_err(|e| format!("Failed reading zip {}: {e}", zip_path.display()))?;
    // Find End of Central Directory (PK\x05\x06) scanning backwards.
    let eocd_sig = [0x50, 0x4b, 0x05, 0x06];
    let search_start = data.len().saturating_sub(65_557);
    let mut eocd_off = None;
    for i in (search_start..=data.len().saturating_sub(22)).rev() {
        if data[i..i + 4] == eocd_sig {
            eocd_off = Some(i);
            break;
        }
    }
    let eocd = eocd_off.ok_or_else(|| "Invalid zip: missing EOCD record".to_string())?;
    let total_entries = read_u16_le(&data, eocd + 10)? as usize;
    let cd_offset = read_u32_le(&data, eocd + 16)? as usize;

    let mut pos = cd_offset;
    for _ in 0..total_entries {
        if data.get(pos..pos + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err("Invalid zip central directory header".to_string());
        }
        let method = read_u16_le(&data, pos + 10)?;
        let comp_size = read_u32_le(&data, pos + 20)? as usize;
        let name_len = read_u16_le(&data, pos + 28)? as usize;
        let extra_len = read_u16_le(&data, pos + 30)? as usize;
        let comment_len = read_u16_le(&data, pos + 32)? as usize;
        let local_off = read_u32_le(&data, pos + 42)? as usize;
        let name_bytes = data
            .get(pos + 46..pos + 46 + name_len)
            .ok_or_else(|| "Truncated zip filename".to_string())?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| format!("Invalid zip UTF-8 name: {e}"))?;
        pos += 46 + name_len + extra_len + comment_len;

        // Guard against zip-slip paths.
        if name.contains("..") || name.starts_with('/') || name.starts_with('\\') {
            return Err(format!("Unsafe zip entry path: {name}"));
        }
        let out_path = dest_dir.join(name);
        if name.ends_with('/') {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("mkdir failed for {}: {e}", out_path.display()))?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir failed for {}: {e}", parent.display()))?;
        }

        if data.get(local_off..local_off + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
            return Err(format!("Invalid local zip header for {name}"));
        }
        let lf_name_len = read_u16_le(&data, local_off + 26)? as usize;
        let lf_extra_len = read_u16_le(&data, local_off + 28)? as usize;
        let data_start = local_off + 30 + lf_name_len + lf_extra_len;
        let comp_slice = data
            .get(data_start..data_start + comp_size)
            .ok_or_else(|| format!("Truncated zip entry data for {name}"))?;

        let bytes = match method {
            0 => comp_slice.to_vec(),
            8 => {
                let mut decoder = DeflateDecoder::new(comp_slice);
                let mut out = Vec::new();
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| format!("Deflate decode failed for {name}: {e}"))?;
                out
            }
            other => return Err(format!("Unsupported zip compression method {other} for {name}")),
        };
        fs::write(&out_path, bytes)
            .map_err(|e| format!("Failed writing {}: {e}", out_path.display()))?;
    }
    Ok(())
}

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn shared_ort_env() -> Result<Environment, String> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("callosa")
            .build()
            .map_err(|e| format!("ort init failed: {e}"))
    });
    match res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => Err(msg.clone()),
    }
}

pub struct Tier1OnnxScorer {
    _temp_dir: Option<TempDir>,
    session: Mutex<Session>,
    tokenizer: Mutex<Tokenizer>,
    expects_token_type_ids: bool,
    pub max_length: usize,
    pub action_temperature: f64,
    pub loop_temperature: f64,
    pub tau_inject: f64,
    pub tau_loop: f64,
}

impl Tier1OnnxScorer {
    pub fn load(
        bundle_path: &Path,
        threads: usize,
        tau_inject_override: Option<f64>,
        tau_loop_override: Option<f64>,
    ) -> Result<Self, String> {
        if !bundle_path.exists() {
            return Err(format!(
                "Tier 1 bundle not found: {}",
                bundle_path.display()
            ));
        }
        let (temp_dir, bdir) = if bundle_path.is_dir() {
            (None, bundle_path.to_path_buf())
        } else {
            let td = tempfile::Builder::new()
                .prefix("callosa_t1_rs_")
                .tempdir()
                .map_err(|e| format!("Failed creating tempdir: {e}"))?;
            extract_zip_to_dir(bundle_path, td.path())?;
            let path = td.path().to_path_buf();
            (Some(td), path)
        };

        let cfg_val: Value = fs::read_to_string(bdir.join("thalamus_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({}));
        let max_length = cfg_val
            .get("max_length")
            .and_then(Value::as_u64)
            .unwrap_or(384) as usize;
        let action_temperature = cfg_val
            .get("action_temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let loop_temperature = cfg_val
            .get("loop_temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let tau_inject = tau_inject_override.unwrap_or_else(|| {
            cfg_val
                .get("tau_inject")
                .and_then(Value::as_f64)
                .unwrap_or(0.45)
        });
        let tau_loop = tau_loop_override.unwrap_or_else(|| {
            cfg_val
                .get("tau_loop")
                .and_then(Value::as_f64)
                .unwrap_or(0.65)
        });

        let model_path = bdir.join("model.onnx");
        let tok_path = bdir.join("tokenizer.json");
        if !model_path.exists() {
            return Err(format!("model.onnx missing in {}", bdir.display()));
        }
        if !tok_path.exists() {
            return Err(format!("tokenizer.json missing in {}", bdir.display()));
        }

        let env = shared_ort_env()?;
        let session = Session::builder(&env)
            .map_err(|e| format!("ort Session::builder failed: {e}"))?
            .with_intra_threads(threads.clamp(1, 16))
            .map_err(|e| format!("ort with_intra_threads failed: {e}"))?
            .commit_from_file(&model_path)
            .map_err(|e| format!("ort commit_from_file failed: {e}"))?;
        let expects_token_type_ids = session
            .inputs()
            .iter()
            .any(|i| i.name() == "token_type_ids");

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("tokenizer load failed: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..Default::default()
            }))
            .map_err(|e| format!("tokenizer truncation failed: {e}"))?;
        tokenizer.with_padding(None);

        Ok(Self {
            _temp_dir: temp_dir,
            session: Mutex::new(session),
            tokenizer: Mutex::new(tokenizer),
            expects_token_type_ids,
            max_length,
            action_temperature,
            loop_temperature,
            tau_inject,
            tau_loop,
        })
    }

    pub fn score_one(
        &self,
        task_goal: &str,
        clause: &str,
        cand: &Candidate,
    ) -> Result<ThalamusScore, String> {
        let text = format_tier1_input(
            task_goal,
            clause,
            &cand.item.region,
            &cand.item.title,
            &cand.item.content,
        );
        let t0 = Instant::now();
        let (ids_i64, mask_i64, types_i64) = {
            let tok = self
                .tokenizer
                .lock()
                .map_err(|_| "tier1 tokenizer mutex poisoned".to_string())?;
            let enc = tok
                .encode(text, true)
                .map_err(|e| format!("tier1 encode failed: {e}"))?;
            let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
            let mask: Vec<i64> = enc.get_attention_mask().iter().map(|&x| x as i64).collect();
            let types: Vec<i64> = enc.get_type_ids().iter().map(|&x| x as i64).collect();
            (ids, mask, types)
        };
        let seq_len = ids_i64.len().max(1);
        let mut ort_inputs: Vec<(&'static str, SessionInputValue<'static>)> = vec![
            (
                "input_ids",
                Tensor::from_array(([1_usize, seq_len], ids_i64))
                    .map_err(|e| format!("ort tensor input_ids failed: {e}"))?
                    .into(),
            ),
            (
                "attention_mask",
                Tensor::from_array(([1_usize, seq_len], mask_i64))
                    .map_err(|e| format!("ort tensor attention_mask failed: {e}"))?
                    .into(),
            ),
        ];
        if self.expects_token_type_ids {
            let tt = if types_i64.len() == seq_len {
                types_i64
            } else {
                vec![0_i64; seq_len]
            };
            ort_inputs.push((
                "token_type_ids",
                Tensor::from_array(([1_usize, seq_len], tt))
                    .map_err(|e| format!("ort tensor token_type_ids failed: {e}"))?
                    .into(),
            ));
        }

        let (action_logits, loop_logit) = {
            let mut session = self
                .session
                .lock()
                .map_err(|_| "tier1 session mutex poisoned".to_string())?;
            let outputs = session
                .run(ort_inputs)
                .map_err(|e| format!("ort session.run failed: {e}"))?;
            let (_, a_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("ort extract action_logits failed: {e}"))?;
            let (_, l_data) = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("ort extract loop_logit failed: {e}"))?;
            (a_data.to_vec(), l_data.first().copied().unwrap_or(0.0) as f64)
        };
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let probs = softmax3(&action_logits, self.action_temperature);
        let l_prob = sigmoid_scalar(loop_logit, self.loop_temperature);
        let pred_a = if probs[2] >= self.tau_inject {
            2
        } else if probs[0] >= probs[1] {
            0
        } else {
            1
        };
        let pred_l = l_prob >= self.tau_loop;
        Ok(ThalamusScore {
            candidate: cand.clone(),
            action_probs: probs,
            action_label: pred_a,
            loop_prob: l_prob,
            loop_flag: pred_l,
            latency_ms,
        })
    }

    pub fn score_candidates_with_budget(
        &self,
        task_goal: &str,
        clause: &str,
        candidates: &[Candidate],
        top_k: usize,
        soft_deadline: Option<Instant>,
    ) -> Result<Vec<ThalamusScore>, String> {
        let mut subset = candidates.to_vec();
        subset.sort_by(|a, b| b.normalized_ratio.total_cmp(&a.normalized_ratio));
        subset.truncate(top_k.max(1));
        let mut out = Vec::with_capacity(subset.len());
        for c in &subset {
            let score = self.score_one(task_goal, clause, c)?;
            let confident_inject = score.action_label == 2 && score.p_inject() >= 0.75;
            out.push(score);
            if confident_inject {
                break;
            }
            if let Some(dl) = soft_deadline {
                if Instant::now() >= dl {
                    break;
                }
            }
        }
        Ok(out)
    }

    pub fn score_candidates(
        &self,
        task_goal: &str,
        clause: &str,
        candidates: &[Candidate],
        top_k: usize,
    ) -> Result<Vec<ThalamusScore>, String> {
        self.score_candidates_with_budget(task_goal, clause, candidates, top_k, None)
    }
}

fn find_llama_server_bin(explicit: &str) -> Option<PathBuf> {
    if !explicit.trim().is_empty() {
        let p = PathBuf::from(explicit.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(env_bin) = std::env::var("CALLOSA_LLAMA_SERVER_BIN") {
        let trimmed = env_bin.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.exists() {
                return Some(p);
            }
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join("llama-server");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        for rel in [
            "src/llama.cpp/build-rocm/bin/llama-server",
            "src/llama.cpp/build/bin/llama-server",
        ] {
            let fb = h.join(rel);
            if fb.exists() {
                return Some(fb);
            }
        }
    }
    for sys_bin in ["/usr/local/bin/llama-server", "/usr/bin/llama-server"] {
        let fb = PathBuf::from(sys_bin);
        if fb.exists() {
            return Some(fb);
        }
    }
    None
}

fn pick_free_port() -> Result<u16, String> {
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind free port failed: {e}"))?;
    Ok(listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?
        .port())
}

struct ManagedLlamaProc {
    child: Child,
    base_url: String,
}

impl Drop for ManagedLlamaProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Tier2Result {
    pub parsed: Tier2Parsed,
    pub first_tok_probs: Tier2FirstTokProbs,
    pub latency_ms: f64,
    pub calibrated_override: Option<String>,
}

pub struct Tier2GgufDistiller {
    client: reqwest::Client,
    cfg: ThalamusConfig,
    call_lock: tokio::sync::Mutex<()>,
    managed: Mutex<Option<ManagedLlamaProc>>,
}

impl Tier2GgufDistiller {
    pub fn new(client: reqwest::Client, cfg: ThalamusConfig) -> Self {
        Self {
            client,
            cfg,
            call_lock: tokio::sync::Mutex::new(()),
            managed: Mutex::new(None),
        }
    }

    async fn ensure_url(&self) -> Result<String, String> {
        if !self.cfg.tier2_server_url.trim().is_empty() {
            return Ok(self.cfg.tier2_server_url.trim_end_matches('/').to_string());
        }
        let base_url = {
            let mut guard = self
                .managed
                .lock()
                .map_err(|_| "tier2 managed mutex poisoned".to_string())?;
            if let Some(ref mut proc) = *guard {
                if let Ok(None) = proc.child.try_wait() {
                    return Ok(proc.base_url.clone());
                }
                *guard = None;
            }
            let gguf = PathBuf::from(&self.cfg.tier2_gguf_path);
            if self.cfg.tier2_gguf_path.is_empty() || !gguf.exists() {
                return Err(format!("Tier 2 GGUF not found: {}", gguf.display()));
            }
            let bin = find_llama_server_bin(&self.cfg.tier2_llama_server_bin)
                .ok_or_else(|| "llama-server binary not found on PATH".to_string())?;
            let port = pick_free_port()?;
            let url = format!("http://127.0.0.1:{port}");
            let mut cmd = Command::new(bin);
            cmd.arg("-m")
                .arg(&gguf)
                .arg("-dev")
                .arg("none")
                .arg("-ngl")
                .arg("0")
                .arg("-t")
                .arg(self.cfg.tier2_threads.to_string())
                .arg("-tb")
                .arg(self.cfg.tier2_threads.to_string())
                .arg("-c")
                .arg(self.cfg.tier2_ctx_size.to_string())
                .arg("-np")
                .arg("1")
                .arg("--no-webui")
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--port")
                .arg(port.to_string())
                .env("HIP_VISIBLE_DEVICES", "")
                .env("ROCR_VISIBLE_DEVICES", "")
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if self.cfg.tier2_cache_reuse > 0 {
                cmd.arg("--cache-reuse")
                    .arg(self.cfg.tier2_cache_reuse.to_string());
            }
            let child = cmd
                .spawn()
                .map_err(|e| format!("Failed spawning CPU llama-server: {e}"))?;
            *guard = Some(ManagedLlamaProc {
                child,
                base_url: url.clone(),
            });
            url
        };

        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Ok(resp) = self
                .client
                .get(format!("{base_url}/health"))
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    return Ok(base_url);
                }
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        if let Ok(mut guard) = self.managed.lock() {
            *guard = None;
        }
        Err(format!("CPU llama-server at {base_url} failed health check"))
    }

    async fn post_completion(
        &self,
        base_url: &str,
        prompt: &str,
        n_predict: usize,
        n_probs: usize,
    ) -> Result<Value, String> {
        let mut payload = json!({
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "cache_prompt": true,
            "stop": ["<|im_end|>", "\n\n"]
        });
        if n_probs > 0 {
            payload["n_probs"] = json!(n_probs);
        }
        let resp = self
            .client
            .post(format!("{base_url}/completion"))
            .timeout(Duration::from_secs(15))
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("tier2 /completion error: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("tier2 HTTP {}", resp.status()));
        }
        resp.json::<Value>()
            .await
            .map_err(|e| format!("tier2 invalid JSON: {e}"))
    }

    pub async fn distill(
        &self,
        task_goal: &str,
        clause: &str,
        cand: &Candidate,
    ) -> Result<Tier2Result, String> {
        let _guard = self.call_lock.lock().await;
        let base_url = self.ensure_url().await?;
        let prompt = format_tier2_prompt(
            task_goal,
            clause,
            &cand.item.region,
            &cand.item.title,
            &cand.item.content,
        );
        let t0 = Instant::now();
        let data = self.post_completion(&base_url, &prompt, 72, 10).await?;
        let raw = data.get("content").and_then(Value::as_str).unwrap_or("");
        let mut parsed = parse_tier2_output(raw);
        let cp_list = data
            .get("completion_probabilities")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let first_tok_probs = extract_tier2_first_tok_probs(cp_list);
        let mut calibrated_override = None;

        if parsed == Tier2Parsed::Skip {
            let override_prefix = if self
                .cfg
                .tier2_tau_inject
                .map(|t| first_tok_probs.p_inject >= t)
                .unwrap_or(false)
            {
                calibrated_override = Some("INJECT".to_string());
                Some("INJECT:")
            } else if self
                .cfg
                .tier2_tau_wrap_up
                .map(|t| first_tok_probs.p_wrap_up >= t)
                .unwrap_or(false)
            {
                calibrated_override = Some("WRAP_UP".to_string());
                Some("WRAP_UP:")
            } else {
                None
            };
            if let Some(prefix) = override_prefix {
                let cont_prompt = format!("{prompt}{prefix}");
                let cont = self.post_completion(&base_url, &cont_prompt, 68, 0).await?;
                let cont_raw = cont.get("content").and_then(Value::as_str).unwrap_or("");
                let combined = format!("{prefix} {}", cont_raw.trim_start());
                parsed = parse_tier2_output(&combined);
            }
        }
        Ok(Tier2Result {
            parsed,
            first_tok_probs,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            calibrated_override,
        })
    }
}

pub struct ThalamusManager {
    client: reqwest::Client,
    tier1_cache: Mutex<HashMap<String, Arc<Tier1OnnxScorer>>>,
    tier2_cache: Mutex<HashMap<String, Arc<Tier2GgufDistiller>>>,
}

impl ThalamusManager {
    pub fn new(client: reqwest::Client) -> Self {
        Self {
            client,
            tier1_cache: Mutex::new(HashMap::new()),
            tier2_cache: Mutex::new(HashMap::new()),
        }
    }

    fn get_tier1(&self, cfg: &ThalamusConfig) -> Result<Arc<Tier1OnnxScorer>, String> {
        let key = format!(
            "{}|{}|{:.4}|{:.4}",
            cfg.tier1_bundle_path, cfg.tier1_threads, cfg.tier1_tau_inject, cfg.tier1_tau_loop
        );
        {
            let guard = self
                .tier1_cache
                .lock()
                .map_err(|_| "tier1_cache poisoned".to_string())?;
            if let Some(s) = guard.get(&key) {
                return Ok(s.clone());
            }
        }
        let scorer = Arc::new(Tier1OnnxScorer::load(
            Path::new(&cfg.tier1_bundle_path),
            cfg.tier1_threads,
            Some(cfg.tier1_tau_inject),
            Some(cfg.tier1_tau_loop),
        )?);
        let mut guard = self
            .tier1_cache
            .lock()
            .map_err(|_| "tier1_cache poisoned".to_string())?;
        guard.insert(key, scorer.clone());
        Ok(scorer)
    }

    fn get_tier2(&self, cfg: &ThalamusConfig) -> Result<Arc<Tier2GgufDistiller>, String> {
        let key = format!(
            "{}|{}|{}|{}|{}|{}|{:?}|{:?}",
            cfg.tier2_gguf_path,
            cfg.tier2_server_url,
            cfg.tier2_llama_server_bin,
            cfg.tier2_threads,
            cfg.tier2_ctx_size,
            cfg.tier2_cache_reuse,
            cfg.tier2_tau_inject,
            cfg.tier2_tau_wrap_up
        );
        let mut guard = self
            .tier2_cache
            .lock()
            .map_err(|_| "tier2_cache poisoned".to_string())?;
        if let Some(d) = guard.get(&key) {
            return Ok(d.clone());
        }
        let d = Arc::new(Tier2GgufDistiller::new(self.client.clone(), cfg.clone()));
        guard.insert(key, d.clone());
        Ok(d)
    }

    fn passthrough(
        cfg: &ThalamusConfig,
        h: &GateDecision,
        loop_streak: usize,
        elapsed_ms: f64,
        fallback_used: bool,
        error: Option<String>,
        top_score: Option<ThalamusScore>,
    ) -> ThalamusDecision {
        ThalamusDecision {
            mode: cfg.mode.clone(),
            fire: h.fire,
            reason: h.reason.clone(),
            winner: h.winner.clone(),
            top_score,
            distilled_whisper: None,
            wrap_up_nudge: None,
            tier2_decision: None,
            loop_streak,
            total_latency_ms: elapsed_ms,
            fallback_used,
            literal_fallback_used: false,
            missing_literals: Vec::new(),
            error,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn evaluate(
        &self,
        cfg: &ThalamusConfig,
        turn_state: &mut ThalamusTurnState,
        task_goal: &str,
        clause: &str,
        cands: &[Candidate],
        heuristic: &GateDecision,
        clause_index: usize,
    ) -> ThalamusDecision {
        let t0 = Instant::now();
        let mode = cfg.mode.trim().to_ascii_lowercase();
        if mode == "off" || cands.is_empty() {
            return Self::passthrough(cfg, heuristic, turn_state.loop_streak, 0.0, false, None, None);
        }

        let eligible: Vec<Candidate> = cands
            .iter()
            .filter(|c| c.normalized_ratio >= cfg.tier1_prefilter_ratio)
            .cloned()
            .collect();
        if eligible.is_empty() {
            return Self::passthrough(
                cfg,
                heuristic,
                turn_state.loop_streak,
                t0.elapsed().as_secs_f64() * 1000.0,
                false,
                None,
                None,
            );
        }

        // Helper for fail-open vs suppress on error/timeout.
        let handle_err = |err: String, elapsed_ms: f64, streak: usize| {
            if cfg.fallback_to_heuristic {
                Self::passthrough(cfg, heuristic, streak, elapsed_ms, true, Some(err), None)
            } else {
                ThalamusDecision {
                    mode: cfg.mode.clone(),
                    fire: false,
                    reason: "thalamus_error_suppress".to_string(),
                    winner: None,
                    top_score: None,
                    distilled_whisper: None,
                    wrap_up_nudge: None,
                    tier2_decision: None,
                    loop_streak: streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: true,
                    literal_fallback_used: false,
                    missing_literals: Vec::new(),
                    error: Some(err),
                }
            }
        };

        if mode == "tier2" {
            let Some(cand) = eligible
                .iter()
                .max_by(|a, b| a.normalized_ratio.total_cmp(&b.normalized_ratio))
                .cloned()
            else {
                return Self::passthrough(cfg, heuristic, turn_state.loop_streak, 0.0, false, None, None);
            };
            let distiller = match self.get_tier2(cfg) {
                Ok(d) => d,
                Err(e) => return handle_err(e, t0.elapsed().as_secs_f64() * 1000.0, turn_state.loop_streak),
            };
            let t2_res = tokio::time::timeout(
                Duration::from_millis(cfg.tier2_timeout_ms),
                distiller.distill(task_goal, clause, &cand),
            )
            .await;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let res = match t2_res {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => return handle_err(e, elapsed_ms, turn_state.loop_streak),
                Err(_) => return handle_err("timeout".to_string(), elapsed_ms, turn_state.loop_streak),
            };
            return match res.parsed {
                Tier2Parsed::Inject(msg) => ThalamusDecision {
                    mode,
                    fire: true,
                    reason: "tier2_inject".to_string(),
                    winner: Some(cand),
                    top_score: None,
                    distilled_whisper: Some(msg),
                    wrap_up_nudge: None,
                    tier2_decision: Some("INJECT".to_string()),
                    loop_streak: turn_state.loop_streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: false,
                    literal_fallback_used: false,
                    missing_literals: Vec::new(),
                    error: None,
                },
                Tier2Parsed::WrapUp(nudge) => {
                    turn_state.loop_streak = 0;
                    ThalamusDecision {
                        mode,
                        fire: true,
                        reason: "tier2_wrap_up".to_string(),
                        winner: Some(cand),
                        top_score: None,
                        distilled_whisper: None,
                        wrap_up_nudge: Some(nudge),
                        tier2_decision: Some("WRAP_UP".to_string()),
                        loop_streak: 0,
                        total_latency_ms: elapsed_ms,
                        fallback_used: false,
                        literal_fallback_used: false,
                        missing_literals: Vec::new(),
                        error: None,
                    }
                }
                Tier2Parsed::Skip => ThalamusDecision {
                    mode,
                    fire: false,
                    reason: "tier2_skip".to_string(),
                    winner: None,
                    top_score: None,
                    distilled_whisper: None,
                    wrap_up_nudge: None,
                    tier2_decision: Some("SKIP".to_string()),
                    loop_streak: turn_state.loop_streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: false,
                    literal_fallback_used: false,
                    missing_literals: Vec::new(),
                    error: None,
                },
                other => Self::passthrough(
                    cfg,
                    heuristic,
                    turn_state.loop_streak,
                    elapsed_ms,
                    true,
                    Some(format!("tier2_{}", other.as_str().to_ascii_lowercase())),
                    None,
                ),
            };
        }

        if cfg.tier1_bundle_path.trim().is_empty() {
            return handle_err(
                "tier1_not_configured".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
                turn_state.loop_streak,
            );
        }

        let cfg_t1 = cfg.clone();
        let goal_owned = task_goal.to_string();
        let clause_owned = clause.to_string();
        let elig_owned = eligible.clone();
        let scorer = match self.get_tier1(cfg) {
            Ok(s) => s,
            Err(e) => return handle_err(e, t0.elapsed().as_secs_f64() * 1000.0, turn_state.loop_streak),
        };
        let soft_dl = Instant::now()
            + Duration::from_millis(cfg_t1.tier1_timeout_ms.saturating_sub(25).max(15));
        let t1_join = tokio::time::timeout(
            Duration::from_millis(cfg.tier1_timeout_ms),
            tokio::task::spawn_blocking(move || {
                scorer.score_candidates_with_budget(
                    &goal_owned,
                    &clause_owned,
                    &elig_owned,
                    cfg_t1.tier1_top_k,
                    Some(soft_dl),
                )
            }),
        )
        .await;
        let mut scores = match t1_join {
            Ok(Ok(Ok(s))) => s,
            Ok(Ok(Err(e))) => {
                return handle_err(e, t0.elapsed().as_secs_f64() * 1000.0, turn_state.loop_streak)
            }
            Ok(Err(e)) => {
                return handle_err(
                    format!("tier1 join error: {e}"),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    turn_state.loop_streak,
                )
            }
            Err(_) => {
                return handle_err(
                    "timeout".to_string(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    turn_state.loop_streak,
                )
            }
        };
        if scores.is_empty() {
            return Self::passthrough(
                cfg,
                heuristic,
                turn_state.loop_streak,
                t0.elapsed().as_secs_f64() * 1000.0,
                false,
                None,
                None,
            );
        }
        scores.sort_by(|a, b| {
            let ap = (a.action_label == 2) as u8;
            let bp = (b.action_label == 2) as u8;
            bp.cmp(&ap).then_with(|| b.p_inject().total_cmp(&a.p_inject()))
        });
        let top = scores[0].clone();
        if scores.iter().any(|s| s.loop_flag) {
            turn_state.loop_streak += 1;
        } else {
            turn_state.loop_streak = 0;
        }

        if mode == "shadow" {
            return Self::passthrough(
                cfg,
                heuristic,
                turn_state.loop_streak,
                t0.elapsed().as_secs_f64() * 1000.0,
                false,
                None,
                Some(top),
            );
        }

        let loop_eligible = clause_index >= cfg.loop_min_clause;
        let (t1_fire, t1_reason, t1_winner) = if top.action_label == 2 {
            (true, "tier1_inject".to_string(), Some(top.candidate.clone()))
        } else if loop_eligible && turn_state.loop_streak >= cfg.loop_min_streak && mode == "cascade"
        {
            (false, "tier1_loop_risk".to_string(), Some(top.candidate.clone()))
        } else {
            (
                false,
                format!("tier1_skip_{}", action_name(top.action_label).to_ascii_lowercase()),
                None,
            )
        };

        if mode == "tier1" || (!t1_fire && t1_reason != "tier1_loop_risk") {
            return ThalamusDecision {
                mode,
                fire: t1_fire,
                reason: t1_reason,
                winner: t1_winner,
                top_score: Some(top),
                distilled_whisper: None,
                wrap_up_nudge: None,
                tier2_decision: None,
                loop_streak: turn_state.loop_streak,
                total_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                fallback_used: false,
                literal_fallback_used: false,
                missing_literals: Vec::new(),
                error: None,
            };
        }

        if cfg.tier2_gguf_path.trim().is_empty() && cfg.tier2_server_url.trim().is_empty() {
            return ThalamusDecision {
                mode,
                fire: t1_fire,
                reason: if t1_fire {
                    "tier1_inject_no_t2".to_string()
                } else {
                    t1_reason
                },
                winner: t1_winner,
                top_score: Some(top),
                distilled_whisper: None,
                wrap_up_nudge: None,
                tier2_decision: None,
                loop_streak: turn_state.loop_streak,
                total_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                fallback_used: true,
                literal_fallback_used: false,
                missing_literals: Vec::new(),
                error: None,
            };
        }

        let distiller = match self.get_tier2(cfg) {
            Ok(d) => d,
            Err(e) => return handle_err(e, t0.elapsed().as_secs_f64() * 1000.0, turn_state.loop_streak),
        };
        let t2_res = tokio::time::timeout(
            Duration::from_millis(cfg.tier2_timeout_ms),
            distiller.distill(task_goal, clause, &top.candidate),
        )
        .await;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let res = match t2_res {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                return ThalamusDecision {
                    mode,
                    fire: t1_fire,
                    reason: "cascade_fallback_error".to_string(),
                    winner: t1_winner,
                    top_score: Some(top),
                    distilled_whisper: None,
                    wrap_up_nudge: None,
                    tier2_decision: None,
                    loop_streak: turn_state.loop_streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: true,
                    literal_fallback_used: false,
                    missing_literals: Vec::new(),
                    error: Some(e),
                }
            }
            Err(_) => {
                return ThalamusDecision {
                    mode,
                    fire: t1_fire,
                    reason: "cascade_fallback_timeout".to_string(),
                    winner: t1_winner,
                    top_score: Some(top),
                    distilled_whisper: None,
                    wrap_up_nudge: None,
                    tier2_decision: None,
                    loop_streak: turn_state.loop_streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: true,
                    literal_fallback_used: false,
                    missing_literals: Vec::new(),
                    error: Some("timeout".to_string()),
                }
            }
        };

        // Never let Tier 2 overwrite a real Tier 1 INJECT_NOW with WRAP_UP.
        let mut parsed = res.parsed;
        let mut suppressed_wrap_up = false;
        if matches!(parsed, Tier2Parsed::WrapUp(_)) && t1_reason == "tier1_inject" {
            let tau_inj = cfg.tier2_tau_inject.unwrap_or(0.35);
            if res.first_tok_probs.p_inject >= tau_inj {
                parsed = Tier2Parsed::Inject(String::new());
                suppressed_wrap_up = true;
            } else {
                parsed = Tier2Parsed::Skip;
            }
        }

        match parsed {
            Tier2Parsed::Inject(msg) if !msg.is_empty() => {
                let (lit_ok, missing) = if cfg.tier2_literal_fallback {
                    check_literal_preservation(&top.candidate.item.title, &top.candidate.item.content, &msg)
                } else {
                    (true, Vec::new())
                };
                ThalamusDecision {
                    mode,
                    fire: true,
                    reason: if lit_ok {
                        "cascade_inject".to_string()
                    } else {
                        "cascade_inject_literal_fallback".to_string()
                    },
                    winner: Some(top.candidate.clone()),
                    top_score: Some(top),
                    distilled_whisper: if lit_ok { Some(msg) } else { None },
                    wrap_up_nudge: None,
                    tier2_decision: Some("INJECT".to_string()),
                    loop_streak: turn_state.loop_streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: !lit_ok,
                    literal_fallback_used: !lit_ok,
                    missing_literals: missing,
                    error: None,
                }
            }
            Tier2Parsed::Inject(_) if suppressed_wrap_up && cfg.tier2_literal_fallback => {
                ThalamusDecision {
                    mode,
                    fire: true,
                    reason: "cascade_inject_literal_fallback".to_string(),
                    winner: Some(top.candidate.clone()),
                    top_score: Some(top),
                    distilled_whisper: None,
                    wrap_up_nudge: None,
                    tier2_decision: Some("INJECT".to_string()),
                    loop_streak: turn_state.loop_streak,
                    total_latency_ms: elapsed_ms,
                    fallback_used: true,
                    literal_fallback_used: true,
                    missing_literals: vec!["wrap_up_suppressed".to_string()],
                    error: None,
                }
            }
            Tier2Parsed::WrapUp(nudge) => {
                turn_state.loop_streak = 0;
                ThalamusDecision {
                    mode,
                    fire: true,
                    reason: "cascade_wrap_up".to_string(),
                    winner: Some(top.candidate.clone()),
                    top_score: Some(top),
                    distilled_whisper: None,
                    wrap_up_nudge: Some(nudge),
                    tier2_decision: Some("WRAP_UP".to_string()),
                    loop_streak: 0,
                    total_latency_ms: elapsed_ms,
                    fallback_used: false,
                    literal_fallback_used: false,
                    missing_literals: Vec::new(),
                    error: None,
                }
            }
            Tier2Parsed::Skip => ThalamusDecision {
                mode,
                fire: false,
                reason: "cascade_t2_skip".to_string(),
                winner: None,
                top_score: Some(top),
                distilled_whisper: None,
                wrap_up_nudge: None,
                tier2_decision: Some("SKIP".to_string()),
                loop_streak: turn_state.loop_streak,
                total_latency_ms: elapsed_ms,
                fallback_used: false,
                literal_fallback_used: false,
                missing_literals: Vec::new(),
                error: None,
            },
            other => ThalamusDecision {
                mode,
                fire: t1_fire,
                reason: format!("cascade_fallback_{}", other.as_str().to_ascii_lowercase()),
                winner: t1_winner,
                top_score: Some(top),
                distilled_whisper: None,
                wrap_up_nudge: None,
                tier2_decision: Some(other.as_str().to_string()),
                loop_streak: turn_state.loop_streak,
                total_latency_ms: elapsed_ms,
                fallback_used: true,
                literal_fallback_used: false,
                missing_literals: Vec::new(),
                error: None,
            },
        }
    }
}

#[allow(dead_code)]
fn _unused_file_import(_: File) {}

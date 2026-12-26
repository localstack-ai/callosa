use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MindsEyeThoughtOutcome {
    pub fire: bool,
    pub rho: f64,
    pub domain: String,
    pub scenario: String,
    pub fault_detected: bool,
    pub fault_codes: Vec<String>,
    pub inner_voice: String,
    pub intuition_block: String,
    pub active_kind: String,
    pub lat_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MindsEyeVerbOutcome {
    pub op: String,
    pub inner_voice: String,
}

#[derive(Debug, Clone)]
pub struct MindsEyeClient {
    client: reqwest::Client,
    base_url: String,
    timeout: Duration,
}

pub fn is_minds_eye_verb(op: &str) -> bool {
    matches!(op, "deduce" | "compile" | "check_model" | "dream")
}

impl MindsEyeClient {
    pub fn new(client: reqwest::Client, base_url: impl Into<String>, timeout_ms: u64) -> Self {
        Self {
            client,
            base_url: base_url.into().trim().trim_end_matches('/').to_string(),
            timeout: Duration::from_millis(timeout_ms.clamp(50, 3000)),
        }
    }

    pub async fn post_thought(
        &self,
        clause: &str,
        task_goal: &str,
        step: usize,
    ) -> Option<MindsEyeThoughtOutcome> {
        if self.base_url.is_empty() || clause.trim().is_empty() {
            return None;
        }
        let url = format!("{}/v3/session/thought", self.base_url);
        let t0 = Instant::now();
        let resp = self
            .client
            .post(&url)
            .timeout(self.timeout)
            .json(&json!({
                "clause": clause,
                "task_goal": task_goal,
                "step": step,
            }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        let fire = body
            .get("thalamus")
            .and_then(|t| t.get("fire"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !fire {
            return None;
        }
        let rho = body
            .get("thalamus")
            .and_then(|t| t.get("rho"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let compiled = body.get("compiled")?;
        if compiled.is_null() {
            return None;
        }
        let domain = compiled
            .get("matched_domain")
            .and_then(Value::as_str)
            .unwrap_or("universal")
            .to_string();
        let scenario = compiled
            .get("matched_scenario")
            .and_then(Value::as_str)
            .unwrap_or("simulation")
            .to_string();
        let fault_detected = compiled
            .get("fault_detected")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let fault_codes: Vec<String> = compiled
            .get("fault_codes")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let intuition_block = compiled
            .get("intuition_block")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let inner_voice = body
            .get("inner_voice")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                if fault_detected {
                    format!("Wait — mentally simulating {scenario} shows a physical fault ({}).", fault_codes.join(", "))
                } else {
                    format!("Quick mental physics check confirms {scenario} is physically valid.")
                }
            });
        let active_kind = body
            .get("active_kind")
            .and_then(Value::as_str)
            .unwrap_or("bond_graph")
            .to_string();

        Some(MindsEyeThoughtOutcome {
            fire,
            rho,
            domain,
            scenario,
            fault_detected,
            fault_codes,
            inner_voice,
            intuition_block,
            active_kind,
            lat_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub async fn execute_verb(&self, raw_tag: &str) -> Option<MindsEyeVerbOutcome> {
        if self.base_url.is_empty() || raw_tag.trim().is_empty() {
            return None;
        }
        let url = format!("{}/v3/verb", self.base_url);
        let resp = self
            .client
            .post(&url)
            .timeout(self.timeout.max(Duration::from_millis(1200)))
            .json(&json!({ "text": raw_tag }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        let op = body
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or("minds_eye")
            .to_string();
        let inner_voice = body
            .get("inner_voice")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if inner_voice.is_empty() {
            return None;
        }
        Some(MindsEyeVerbOutcome { op, inner_voice })
    }
}

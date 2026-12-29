use crate::cognitive::models::{Candidate, GateDecision, MemoryItem, WorkingMemory};
use crate::config::GateConfig;
use regex::Regex;
use std::collections::HashSet;
use std::sync::OnceLock;

fn title_tok_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9_]+").expect("valid title token regex"))
}

fn title_tokens(title: &str) -> HashSet<String> {
    let low = title.to_ascii_lowercase();
    title_tok_regex()
        .find_iter(&low)
        .map(|m| m.as_str())
        .filter(|tok| {
            tok.len() >= 3
                && !matches!(
                    *tok,
                    "the" | "and" | "for" | "with" | "from" | "into" | "that" | "this" | "does"
                        | "exact" | "standard" | "verdict" | "note" | "poke" | "non" | "per" | "via"
                        | "about"
                )
        })
        .map(str::to_string)
        .collect()
}

pub fn trust_weight(trust_score: f64, stage: &str) -> f64 {
    let mult = match stage {
        "graduated" => 1.05,
        "probationary" => 0.90,
        "candidate" => 0.75,
        "demoted" | "quarantined" => 0.0,
        _ => 0.85,
    };
    trust_score.clamp(0.0, 1.2) * mult
}

pub struct MetacognitiveGate {
    config: GateConfig,
    delivered_unknown_brain_ids: HashSet<i64>,
    delivered_keys: HashSet<(String, i64)>,
    delivered_title_tokens: Vec<HashSet<String>>,
    pub last_interrupt_token: isize,
    pub turn_interrupt_count: usize,
}

impl MetacognitiveGate {
    pub fn new(config: GateConfig) -> Self {
        Self {
            config,
            delivered_unknown_brain_ids: HashSet::new(),
            delivered_keys: HashSet::new(),
            delivered_title_tokens: Vec::new(),
            last_interrupt_token: -10_000,
            turn_interrupt_count: 0,
        }
    }

    pub fn mark_delivered(&mut self, brain: &str, item_id: i64, title: &str) {
        let key_brain = brain.trim();
        if key_brain.is_empty() {
            self.delivered_unknown_brain_ids.insert(item_id);
        } else {
            self.delivered_keys.insert((key_brain.to_string(), item_id));
        }
        self.record_seen_title(title);
    }

    pub fn record_seen_title(&mut self, title: &str) {
        let toks = title_tokens(title);
        if !toks.is_empty() {
            self.delivered_title_tokens.push(toks);
        }
    }

    pub fn can_scan(&self, current_token_offset: isize) -> bool {
        self.turn_interrupt_count < self.config.max_subconscious_interrupts
            && (current_token_offset - self.last_interrupt_token)
                >= self.config.cooldown_tokens as isize
    }

    fn is_delivered(&self, item: &MemoryItem) -> bool {
        self.delivered_keys.contains(&(item.brain.clone(), item.id))
            || self.delivered_unknown_brain_ids.contains(&item.id)
    }

    fn max_title_overlap(&self, title: &str) -> f64 {
        let cand_toks = title_tokens(title);
        if cand_toks.is_empty() || self.delivered_title_tokens.is_empty() {
            return 0.0;
        }
        let mut best = 0.0_f64;
        for prev in &self.delivered_title_tokens {
            let inter = cand_toks.intersection(prev).count();
            if inter == 0 {
                continue;
            }
            let union = cand_toks.union(prev).count();
            if union > 0 {
                best = best.max(inter as f64 / union as f64);
            }
        }
        best
    }

    pub fn effective_threshold(&self, item: &MemoryItem, wm: &WorkingMemory) -> f64 {
        let t = &self.config.thresholds;
        let cited = wm.cited_ids();
        let is_conflict = item
            .supersedes_id
            .map(|sid| cited.contains(&sid))
            .unwrap_or(false)
            || item.anchor_changed;

        let base = if is_conflict {
            *t.get("tau_conflict").unwrap_or(&0.74)
        } else if item.region == "amygdala" {
            *t.get("tau_amyg").unwrap_or(&0.68)
        } else if item.region == "pfc" {
            *t.get("tau_pfc").unwrap_or(&0.76)
        } else if item.region == "basal_ganglia" || item.stage == "graduated" {
            let in_primary = wm.mounted_brains.iter().take(2).any(|b| b == &item.brain);
            if in_primary {
                *t.get("tau_play").unwrap_or(&0.78)
            } else {
                *t.get("tau_bridge").unwrap_or(&0.82)
            }
        } else if item.region == "hippocampus" {
            *t.get("tau_hipp").unwrap_or(&0.88)
        } else {
            *t.get("tau_neocortex").unwrap_or(&0.80)
        };

        (base * self.config.threshold_scale).max(0.05)
    }

    pub fn score_candidate(&self, mut cand: Candidate, wm: &WorkingMemory) -> Candidate {
        let item = &cand.item;
        let has_meta_tag = item
            .tags
            .iter()
            .any(|t| t.to_ascii_lowercase().starts_with("meta:"));
        let is_provenance_only = item.content.contains("[PROVENANCE ONLY");
        let tau = self.effective_threshold(item, wm);

        if self.is_delivered(item)
            || matches!(item.stage.as_str(), "demoted" | "quarantined")
            || has_meta_tag
            || is_provenance_only
        {
            cand.raw_salience = 0.0;
            cand.threshold = tau;
            cand.normalized_ratio = 0.0;
            return cand;
        }

        let cited = wm.cited_ids();
        let is_conflict = item
            .supersedes_id
            .map(|sid| cited.contains(&sid))
            .unwrap_or(false)
            || item.anchor_changed;

        let overlap = if is_conflict {
            0.0
        } else {
            self.max_title_overlap(&item.title)
        };
        if overlap >= self.config.title_overlap_threshold.max(0.65) {
            cand.raw_salience = 0.0;
            cand.threshold = tau;
            cand.normalized_ratio = 0.0;
            return cand;
        }

        let reg_prio = *self
            .config
            .region_priority
            .get(&item.region)
            .unwrap_or(&1.0);
        let mut salience = cand.similarity * trust_weight(item.trust_score, &item.stage) * reg_prio;
        if is_conflict {
            salience *= self.config.conflict_boost;
        } else if overlap >= self.config.title_overlap_threshold {
            salience *= 0.55;
        }

        cand.raw_salience = salience;
        cand.threshold = tau;
        cand.normalized_ratio = if tau > 0.0 { salience / tau } else { 0.0 };
        cand
    }

    pub fn evaluate_preview(
        &self,
        candidates: &[Candidate],
        wm: &WorkingMemory,
        current_token_offset: isize,
        scan_latency_ms: f64,
    ) -> GateDecision {
        if candidates.is_empty() {
            return GateDecision {
                fire: false,
                reason: "no_candidates".to_string(),
                winner: None,
                evaluated_count: 0,
                scan_latency_ms,
            };
        }

        if self.turn_interrupt_count >= self.config.max_subconscious_interrupts {
            return GateDecision {
                fire: false,
                reason: "budget".to_string(),
                winner: None,
                evaluated_count: candidates.len(),
                scan_latency_ms,
            };
        }

        if current_token_offset - self.last_interrupt_token < self.config.cooldown_tokens as isize {
            return GateDecision {
                fire: false,
                reason: "cooldown".to_string(),
                winner: None,
                evaluated_count: candidates.len(),
                scan_latency_ms,
            };
        }

        let any_unseen = candidates.iter().any(|c| !self.is_delivered(&c.item));
        if !any_unseen {
            return GateDecision {
                fire: false,
                reason: "dedup".to_string(),
                winner: None,
                evaluated_count: candidates.len(),
                scan_latency_ms,
            };
        }

        let scored: Vec<Candidate> = candidates
            .iter()
            .cloned()
            .map(|c| self.score_candidate(c, wm))
            .collect();

        let winner = scored
            .iter()
            .cloned()
            .max_by(|a, b| a.normalized_ratio.total_cmp(&b.normalized_ratio));

        if let Some(m_star) = winner {
            if m_star.normalized_ratio >= 1.0 {
                return GateDecision {
                    fire: true,
                    reason: "fired".to_string(),
                    winner: Some(m_star),
                    evaluated_count: scored.len(),
                    scan_latency_ms,
                };
            }
            return GateDecision {
                fire: false,
                reason: "below_tau".to_string(),
                winner: Some(m_star),
                evaluated_count: scored.len(),
                scan_latency_ms,
            };
        }

        GateDecision {
            fire: false,
            reason: "no_candidates".to_string(),
            winner: None,
            evaluated_count: scored.len(),
            scan_latency_ms,
        }
    }

    pub fn evaluate(
        &mut self,
        candidates: &[Candidate],
        wm: &WorkingMemory,
        current_token_offset: isize,
        scan_latency_ms: f64,
    ) -> GateDecision {
        let dec = self.evaluate_preview(candidates, wm, current_token_offset, scan_latency_ms);
        if dec.fire {
            if let Some(ref m_star) = dec.winner {
                self.mark_delivered(&m_star.item.brain, m_star.item.id, &m_star.item.title);
                self.last_interrupt_token = current_token_offset;
                self.turn_interrupt_count += 1;
            }
        }
        dec
    }
}

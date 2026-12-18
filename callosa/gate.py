from __future__ import annotations

import re
from callosa.config import GateConfig
from callosa.models import Candidate, GateDecision, MemoryItem
from callosa.working_memory import WorkingMemory

_TITLE_STOP = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "does", "exact",
    "standard", "verdict", "note", "poke", "non", "per", "vs", "via", "about",
})
_TITLE_TOK_RE = re.compile(r"[a-z0-9_]+")


def _title_tokens(title: str) -> set[str]:
    return {
        t
        for t in _TITLE_TOK_RE.findall((title or "").lower())
        if len(t) >= 3 and t not in _TITLE_STOP
    }


def trust_weight(trust_score: float, stage: str) -> float:
    stage_mult = {
        "graduated": 1.05,
        "probationary": 0.90,
        "candidate": 0.75,
        "demoted": 0.0,
        "quarantined": 0.0,
    }.get(stage, 0.85)
    return max(0.0, min(1.2, trust_score)) * stage_mult


class MetacognitiveGate:
    """Threshold-normalized Metacognitive Interrupt Gate implementing Equation 3.3."""

    def __init__(self, config: GateConfig) -> None:
        self.config = config
        self.delivered_ids: set[int] = set()
        self.delivered_keys: set[tuple[str, int]] = set()
        self.delivered_title_tokens: list[set[str]] = []
        self.last_interrupt_token: int = -10_000
        self.turn_interrupt_count: int = 0

    def reset_turn(self, clear_session_dedup: bool = False) -> None:
        self.last_interrupt_token = -10_000
        self.turn_interrupt_count = 0
        if clear_session_dedup:
            self.delivered_ids.clear()
            self.delivered_keys.clear()
            self.delivered_title_tokens.clear()

    def mark_delivered(self, brain: str, item_id: int, title: str = "") -> None:
        self.delivered_keys.add((brain or "project", item_id))
        if title:
            self.record_delivered_title(title)

    def _is_delivered(self, item: MemoryItem) -> bool:
        return (item.brain, item.id) in self.delivered_keys or item.id in self.delivered_ids

    def record_delivered_title(self, title: str) -> None:
        toks = _title_tokens(title)
        if toks:
            self.delivered_title_tokens.append(toks)

    def _max_title_overlap(self, title: str) -> float:
        cand_toks = _title_tokens(title)
        if not cand_toks or not self.delivered_title_tokens:
            return 0.0
        best = 0.0
        for prev in self.delivered_title_tokens:
            inter = len(cand_toks & prev)
            if inter == 0:
                continue
            union = len(cand_toks | prev)
            jaccard = inter / union if union else 0.0
            if jaccard > best:
                best = jaccard
        return best

    def effective_threshold(self, item: MemoryItem, wm: WorkingMemory) -> float:
        t = self.config.thresholds
        if (item.supersedes_id and item.supersedes_id in wm.cited_ids) or item.anchor_changed:
            return t.get("tau_conflict", 0.74)
        if item.region == "amygdala":
            return t.get("tau_amyg", 0.72)
        if item.region == "pfc":
            return t.get("tau_pfc", 0.76)
        if item.region == "basal_ganglia" or item.stage == "graduated":
            if item.brain not in wm.mounted_brains[:2]:
                return t.get("tau_bridge", 0.82)
            return t.get("tau_play", 0.78)
        if item.region == "hippocampus":
            return t.get("tau_hipp", 0.88)
        return t.get("tau_neocortex", 0.80)

    def score_candidate(self, cand: Candidate, wm: WorkingMemory) -> Candidate:
        item = cand.item
        if (
            self._is_delivered(item)
            or item.stage in {"demoted", "quarantined"}
            or any(str(t).lower().startswith("meta:") for t in (item.tags or []))
            or "[PROVENANCE ONLY" in (item.content or "")
        ):
            cand.raw_salience = 0.0
            cand.threshold = self.effective_threshold(item, wm)
            cand.normalized_ratio = 0.0
            return cand

        is_conflict = bool(
            (item.supersedes_id and item.supersedes_id in wm.cited_ids) or item.anchor_changed
        )

        # Topic/title redundancy guard: prevent sibling notes on the same subtopic from
        # burning multiple interrupt slots, while never suppressing genuine rule conflicts.
        overlap_thresh = getattr(self.config, "title_overlap_threshold", 0.45)
        overlap = 0.0 if is_conflict else self._max_title_overlap(item.title)
        if overlap >= max(0.65, overlap_thresh):
            cand.raw_salience = 0.0
            cand.threshold = self.effective_threshold(item, wm)
            cand.normalized_ratio = 0.0
            return cand

        reg_prio = self.config.region_priority.get(item.region, 1.0)
        salience = cand.similarity * trust_weight(item.trust_score, item.stage) * reg_prio
        if is_conflict:
            salience *= self.config.conflict_boost
        elif overlap >= overlap_thresh:
            salience *= 0.55

        tau = self.effective_threshold(item, wm)
        cand.raw_salience = salience
        cand.threshold = tau
        cand.normalized_ratio = salience / tau if tau > 0 else 0.0
        return cand

    def evaluate(
        self,
        candidates: list[Candidate],
        wm: WorkingMemory,
        current_token_offset: int,
        scan_latency_ms: float = 0.0,
    ) -> GateDecision:
        if not candidates:
            return GateDecision(
                fire=False,
                reason="no_candidates",
                evaluated_count=0,
                scan_latency_ms=scan_latency_ms,
            )

        if self.turn_interrupt_count >= self.config.max_subconscious_interrupts:
            return GateDecision(
                fire=False,
                reason="budget",
                evaluated_count=len(candidates),
                scan_latency_ms=scan_latency_ms,
            )

        if (current_token_offset - self.last_interrupt_token) < self.config.cooldown_tokens:
            return GateDecision(
                fire=False,
                reason="cooldown",
                evaluated_count=len(candidates),
                scan_latency_ms=scan_latency_ms,
            )

        unseen = [c for c in candidates if not self._is_delivered(c.item)]
        if not unseen:
            return GateDecision(
                fire=False,
                reason="dedup",
                evaluated_count=len(candidates),
                scan_latency_ms=scan_latency_ms,
            )

        scored = [self.score_candidate(c.model_copy(deep=True), wm) for c in candidates]
        m_star = max(scored, key=lambda c: c.normalized_ratio)

        if m_star.normalized_ratio >= 1.0:
            self.mark_delivered(m_star.item.brain, m_star.item.id, m_star.item.title)
            self.last_interrupt_token = current_token_offset
            self.turn_interrupt_count += 1
            return GateDecision(
                fire=True,
                reason="fired",
                winner=m_star,
                evaluated_count=len(scored),
                scan_latency_ms=scan_latency_ms,
            )

        return GateDecision(
            fire=False,
            reason="below_tau",
            winner=m_star,
            evaluated_count=len(scored),
            scan_latency_ms=scan_latency_ms,
        )

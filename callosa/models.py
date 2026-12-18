from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

BrainRegion = Literal[
    "pfc",
    "hippocampus",
    "neocortex",
    "basal_ganglia",
    "occipital",
    "temporal",
    "amygdala",
]

LessonStage = Literal["candidate", "probationary", "graduated", "demoted", "quarantined"]


class MemoryItem(BaseModel):
    id: int
    brain: str = "project"
    region: BrainRegion = "neocortex"
    title: str
    content: str
    trust_score: float = 0.85
    stage: LessonStage = "graduated"
    origin: str = "user_explicit"
    supersedes_id: int | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    anchor_changed: bool = False
    tags: list[str] = Field(default_factory=list)

    def epistemic_badge(self) -> str:
        parts: list[str] = []
        if self.region == "amygdala":
            parts.append(f"amygdala trust={self.trust_score:.2f}")
        elif self.stage == "graduated":
            parts.append("graduated 3/3")
        elif self.stage == "probationary":
            parts.append("probationary 2/3")
        elif self.stage == "candidate":
            parts.append("candidate 1/3")
        else:
            parts.append(f"{self.stage} {self.trust_score:.2f}")
        if self.anchor_changed:
            parts.append("anchor_changed")
        return "[" + " | ".join(parts) + "]"


class Candidate(BaseModel):
    item: MemoryItem
    similarity: float
    raw_salience: float = 0.0
    threshold: float = 1.0
    normalized_ratio: float = 0.0


class CitedMemory(BaseModel):
    id: int
    brain: str = "project"
    region: str
    badge: str
    summary: str
    channel: Literal["upfront", "conscious", "subconscious"] = "subconscious"


class VerbCall(BaseModel):
    op: Literal["recall", "walk", "lineage", "tensions", "bridge", "scratchpad"]
    attrs: dict[str, str] = Field(default_factory=dict)
    raw_tag: str = ""


class GateDecision(BaseModel):
    fire: bool
    reason: Literal["fired", "no_candidates", "below_tau", "cooldown", "budget", "dedup"]
    winner: Candidate | None = None
    evaluated_count: int = 0
    scan_latency_ms: float = 0.0


class InjectedEvent(BaseModel):
    memory_id: int
    channel: Literal["conscious", "subconscious"]
    region: str
    badge: str
    summary: str
    clause_index: int
    token_offset: int
    local_adoption: Literal["adopted", "ignored", "rejected", "pending"] = "pending"


class RunResult(BaseModel):
    run_id: str
    arm: int
    prompt: str
    think_text: str
    answer_text: str
    full_text: str
    think_tokens: int
    prefill_tokens: int
    completion_tokens: int
    wall_clock_ms: float
    scan_latencies_ms: list[float] = Field(default_factory=list)
    conscious_calls: int = 0
    subconscious_interrupts: int = 0
    injections: list[InjectedEvent] = Field(default_factory=list)
    trace_path: str = ""

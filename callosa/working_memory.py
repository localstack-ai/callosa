from __future__ import annotations

import json
import re
from pydantic import BaseModel, Field
from callosa.models import CitedMemory, MemoryItem

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
    "what", "which", "while", "have", "will", "your", "about", "without", "using",
    "before", "after", "make", "sure", "need", "should", "would", "could", "update",
    "write", "build", "create", "please", "system", "task", "step",
    # Filter noisy title/interrogative/meta words that pollute [ctx: ...] anchors
    "does", "did", "done", "doing", "exact", "standard", "verdict", "evolving",
    "poke", "note", "notes", "summary", "overview", "analysis", "check", "verified",
    "pinned", "against", "primary", "sources", "chain", "derived", "model", "paper",
    "result", "results", "test", "case", "item", "memory", "fact", "rule", "warning",
    "also", "only", "just", "very", "more", "most", "some", "such", "than", "then",
    "them", "they", "there", "these", "those", "their", "been", "being", "were",
    "here", "under", "over", "onto", "between", "through", "during", "explain",
    "derive", "compute", "evaluate", "compare", "address", "whether",
    "session", "traceback", "kanban", "failed", "completed", "deliverables",
    "workspace", "trigger", "observed", "diagnostics",
    # Built-in agent tool names (prevent false matches against library/code memories)
    "write_file", "read_file", "patch_file", "search_files", "list_files",
    "terminal", "execute_code", "memory_recall", "memory_remember",
    "memory_lesson_add", "memory_lesson_outcome", "apply_patch", "run_command", "todo",
}

ENTITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_./:-]{2,}")
_SESSION_ID_RE = re.compile(r"^(?:local|sess|run|task|proxy|arm\d+|t)[-_][0-9a-f]{6,}$", re.IGNORECASE)
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{8,}$", re.IGNORECASE)


def _is_noisy_entity(tok: str) -> bool:
    low = tok.lower()
    if tok.count("/") >= 2 or low.startswith(("home/", "tmp/", "usr/", "var/", "etc/")):
        return True
    if _SESSION_ID_RE.match(tok) or _HEX_HASH_RE.match(tok):
        return True
    return False


def _entity_priority(tok: str) -> tuple[int, int]:
    """Rank domain-specific technical anchors ahead of generic capitalized prose words."""
    has_sep = any(ch in tok for ch in ("_", "-", "/", ":"))
    has_digit = any(ch.isdigit() for ch in tok)
    is_acronym = tok.isupper() and len(tok) >= 2
    is_camel = any(ch.isupper() for ch in tok[1:]) and any(ch.islower() for ch in tok)
    if has_sep or has_digit:
        return (3, len(tok))
    if is_acronym or is_camel:
        return (2, len(tok))
    return (1, len(tok))


def extract_entities(text: str, limit: int = 6) -> list[str]:
    candidates: list[tuple[tuple[int, int], int, str]] = []
    seen_low: set[str] = set()
    for pos, match in enumerate(ENTITY_RE.finditer(text or "")):
        tok = match.group(0).strip(".:/")
        low = tok.lower()
        if low in STOPWORDS or len(low) < 3 or low in seen_low or _is_noisy_entity(tok):
            continue
        seen_low.add(low)
        candidates.append((_entity_priority(tok), -pos, tok))
    candidates.sort(reverse=True)
    return [tok for _, _, tok in candidates[:limit]]


class WorkingMemory(BaseModel):
    goal: str
    mounted_brains: list[str] = Field(default_factory=lambda: ["permanent", "project"])
    entity_anchors: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    cited_memories: list[CitedMemory] = Field(default_factory=list)
    open_tensions: list[str] = Field(default_factory=list)
    active_hypotheses: list[str] = Field(default_factory=list)
    scratch: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_prompt(cls, prompt: str, mounted_brains: list[str] | None = None) -> "WorkingMemory":
        anchors = extract_entities(prompt, limit=6)
        return cls(
            goal=prompt.strip()[:180],
            mounted_brains=list(mounted_brains) if mounted_brains else ["permanent", "project"],
            entity_anchors=anchors,
        )

    @property
    def cited_ids(self) -> set[int]:
        return {c.id for c in self.cited_memories}

    def record_memory(
        self,
        item: MemoryItem,
        channel: str = "subconscious",
        max_anchors: int = 6,
    ) -> None:
        if not any(c.id == item.id and c.brain == item.brain for c in self.cited_memories):
            self.cited_memories.append(
                CitedMemory(
                    id=item.id,
                    brain=item.brain,
                    region=item.region,
                    badge=item.epistemic_badge(),
                    summary=item.title[:100],
                    channel=channel,  # type: ignore[arg-type]
                )
            )
        if item.anchor_changed:
            msg = f"Item #{item.id} ({item.title}) has anchor_changed"
            if msg not in self.open_tensions:
                self.open_tensions.append(msg)
        for ent in extract_entities(f"{item.title} {' '.join(item.tags)}", limit=2):
            if ent.lower() not in [e.lower() for e in self.entity_anchors]:
                self.entity_anchors.insert(0, ent)
        self.entity_anchors = self.entity_anchors[:max_anchors]

    def apply_scratchpad(self, action: str, key: str, value: str = "") -> None:
        if action == "clear":
            self.scratch.pop(key, None)
        else:
            self.scratch[key] = value[:140]
            for ent in extract_entities(value, limit=2):
                if ent.lower() not in [e.lower() for e in self.entity_anchors]:
                    self.entity_anchors.insert(0, ent)
            self.entity_anchors = self.entity_anchors[:6]

    def compact_json(self, max_chars: int = 1100) -> str:
        payload = {
            "goal": self.goal[:140],
            "mounted_brains": self.mounted_brains,
            "entity_anchors": self.entity_anchors[:4],
            "constraints": self.constraints[:4],
            "cited_memories": [c.model_dump() for c in self.cited_memories[-5:]],
            "open_tensions": self.open_tensions[-3:],
            "scratch": self.scratch,
        }
        raw = json.dumps(payload, ensure_ascii=True)
        return raw[:max_chars]

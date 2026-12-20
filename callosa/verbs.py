from __future__ import annotations

import re
from callosa.models import MemoryItem, VerbCall

VALID_OPS = {"recall", "walk", "lineage", "tensions", "bridge", "scratchpad"}

# Lenient parser supporting double-quoted, single-quoted, or unquoted attributes for sub-3B resilience
BRAIN_TAG_RE = re.compile(r"<brain\s+([^>]*?)/?>", re.IGNORECASE | re.DOTALL)
ATTR_RE = re.compile(
    r"""([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`/]+))"""
)

# Inline bracket verbs for first-person inner-voice reasoning:
# [walk #8271], [walk 8271 hops=2], [lineage #415], [recall "topic"], [tensions "topic"], [bridge "concept"]
_PLACEHOLDER_QUERIES = frozenset({
    "query", "topic", "search", "concept", "text", "term", "...", "your query", "your topic", "id",
})
BRACKET_VERB_RE = re.compile(
    r"\[\s*(?P<op>walk|lineage)\s+#?(?P<id>\d+)(?:\s+(?P<rest>[^\]]*?))?\s*\]"
    r"|\[\s*(?P<qop>recall|tensions|bridge)\s+(?:\"(?P<dq>[^\"\n]{1,200})\"|'(?P<sq>[^'\n]{1,200})')\s*\]",
    re.IGNORECASE,
)
INLINE_VERB_RE = re.compile(
    r"(?:<brain\b[^>]*/>"
    r"|\[\s*(?:walk|lineage)\s+#?\d+(?:\s+[^\]]*?)?\s*\]"
    r"|\[\s*(?:recall|tensions|bridge)\s+(?:\"[^\"\n]{1,200}\"|'[^'\n]{1,200}')\s*\])",
    re.IGNORECASE | re.DOTALL,
)


def _is_valid_query(q: str) -> bool:
    cleaned = (q or "").strip()
    if len(cleaned) < 3:
        return False
    low = cleaned.lower().strip(". ")
    if len(low) < 3 or low in _PLACEHOLDER_QUERIES:
        return False
    return True


def _parse_single_bracket_verb(m: re.Match[str]) -> VerbCall | None:
    if m.group("op"):
        op = m.group("op").lower()
        attrs: dict[str, str] = {"id": m.group("id")}
        rest = m.group("rest") or ""
        for am in ATTR_RE.finditer(rest):
            k = am.group(1).lower()
            v = am.group(2) if am.group(2) is not None else (am.group(3) if am.group(3) is not None else am.group(4) or "")
            if k in {"rels", "hops"} and v.strip():
                attrs[k] = v.strip()
        return VerbCall(op=op, attrs=attrs, raw_tag=m.group(0))  # type: ignore[arg-type]
    if m.group("qop"):
        op = m.group("qop").lower()
        q = (m.group("dq") if m.group("dq") is not None else (m.group("sq") or "")).strip()
        if not _is_valid_query(q):
            return None
        key = "query" if op == "recall" else ("topic" if op == "tensions" else "concept")
        return VerbCall(op=op, attrs={key: q}, raw_tag=m.group(0))  # type: ignore[arg-type]
    return None


def parse_verb_tag(text: str) -> VerbCall | None:
    """Extract the latest valid <brain .../> tag or inline [walk #id] / [recall "..."] verb."""
    candidates: list[tuple[int, VerbCall]] = []
    for m in BRAIN_TAG_RE.finditer(text or ""):
        attr_blob = m.group(1)
        attrs: dict[str, str] = {}
        for am in ATTR_RE.finditer(attr_blob):
            key = am.group(1).lower()
            val = am.group(2) if am.group(2) is not None else (am.group(3) if am.group(3) is not None else am.group(4) or "")
            attrs[key] = val.strip()
        op = attrs.pop("op", "").lower()
        if op in VALID_OPS:
            candidates.append((m.start(), VerbCall(op=op, attrs=attrs, raw_tag=m.group(0))))  # type: ignore[arg-type]
    for m in BRACKET_VERB_RE.finditer(text or ""):
        parsed = _parse_single_bracket_verb(m)
        if parsed is not None:
            candidates.append((m.start(), parsed))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[-1][1]


def format_mem_block(
    op: str,
    items: list[MemoryItem],
    note: str = "",
    max_tokens: int = 220,
    small_model_safe: bool = False,
) -> str:
    budget_tokens = min(max_tokens, 120) if small_model_safe else max_tokens
    max_chars = budget_tokens * 4
    if not items and not note:
        return f'<mem op="{op}" status="empty" />'
    lines: list[str] = [f'<mem op="{op}">']
    if note:
        lines.append(f"  note: {note}")
    for item in items:
        validity = ""
        if item.valid_from or item.valid_until:
            validity = f" (valid {item.valid_from or '*'}..{item.valid_until or 'now'})"
        entry = f"  - #{item.id} [{item.brain}/{item.region}] {item.epistemic_badge()}{validity} {item.title}: {item.content}"
        lines.append(entry[:320])
    lines.append("</mem>")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 10].rstrip() + "\n</mem>"
    return joined


def format_intuition_block(item: MemoryItem, max_tokens: int = 180) -> str:
    max_chars = max_tokens * 4
    body = f"{item.title} — {item.content}".strip()
    prefix = f'<intuition id="{item.id}" region="{item.region}" badge="{item.epistemic_badge()}">'
    suffix = "</intuition>"
    expand_hint = f" [... truncated; memory #{item.id} has additional detail]"
    avail = max(80, max_chars - len(prefix) - len(suffix))
    if len(body) <= avail:
        return f"{prefix}{body}{suffix}"

    cut_budget = max(60, avail - len(expand_hint))
    window = body[:cut_budget]
    cut = max(window.rfind(". "), window.rfind("; "), window.rfind("\n"))
    if cut < cut_budget // 2:
        cut = window.rfind(" ")
    trimmed = (window[: cut + 1] if cut > 0 else window).rstrip()
    return f"{prefix}{trimmed}{expand_hint}{suffix}"


def _clean_single_line(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


_INNER_VOICE_LEADS: dict[str, tuple[str, ...]] = {
    "amygdala": (
        "Wait — watch out for this pitfall (#{id}): ",
        "Hold on, there is a known failure mode here (#{id}): ",
        "Careful — I ran into a similar trap before (#{id}): ",
        "Pause and double-check this gotcha (#{id}): ",
        "Quick caution from prior experience (#{id}): ",
        "One subtle trap to guard against (#{id}): ",
    ),
    "pfc": (
        "Wait — I should respect this rule (#{id}): ",
        "Hold on, there is a constraint to follow here (#{id}): ",
        "Keep this invariant in mind (#{id}): ",
        "Remember this policy before proceeding (#{id}): ",
    ),
    "pattern": (
        "Wait — a useful pattern comes to mind (#{id}): ",
        "Hold on, I recall a reliable approach here (#{id}): ",
        "This reminds me of a known workflow (#{id}): ",
        "From prior experience, this pattern works well (#{id}): ",
    ),
    "default": (
        "Wait — a relevant note comes to mind (#{id}): ",
        "Hold on, I remember something relevant (#{id}): ",
        "Quick note from prior work (#{id}): ",
        "Something useful from earlier experience (#{id}): ",
    ),
}


def format_intuition_inner_voice(
    item: MemoryItem,
    max_tokens: int = 180,
    cue_mode: str = "standard",
    has_links: bool = False,
) -> tuple[str, str]:
    """Format a subconscious intuition with varied leads and zero repeated trailing boilerplate."""
    max_chars = max(140, max_tokens * 4)
    region = (item.region or "").lower()
    if region == "amygdala":
        bucket = "amygdala"
    elif region == "pfc":
        bucket = "pfc"
    elif region in {"basal_ganglia", "neocortex"}:
        bucket = "pattern"
    else:
        bucket = "default"
    leads = _INNER_VOICE_LEADS[bucket]
    lead = leads[int(item.id) % len(leads)].format(id=item.id)

    body = _clean_single_line(f"{item.title} — {item.content}")
    trunc_suffix = f"... (truncated; full note & linked memories via [walk #{item.id}])."
    link_suffix = f" (related notes: [walk #{item.id}])." if has_links else ""
    cue = ""

    # Leave complete memories without a truncation prompt; show compact edge hint only if graph links exist.
    avail = max(60, max_chars - len(lead) - len(link_suffix) - 1)
    if len(body) <= avail:
        return f"{lead}{body.rstrip('. ')}.{link_suffix}", cue

    cut_budget = max(50, max_chars - len(lead) - len(trunc_suffix))
    window = body[:cut_budget]
    cut = max(window.rfind(". "), window.rfind("; "))
    if cut < cut_budget // 2:
        cut = window.rfind(" ")
    trimmed = (window[: cut + 1] if cut > 0 else window).rstrip(" .,;:")
    return f"{lead}{trimmed}{trunc_suffix}", cue


def format_mem_inner_voice(
    op: str,
    items: list[MemoryItem],
    note: str = "",
    max_tokens: int = 320,
    small_model_safe: bool = False,
) -> tuple[str, str]:
    """Format conscious verb results with zero XML tags, uncapped walk roots, and no boilerplate cue."""
    if op == "dedup":
        return (
            "(I already pulled that memory earlier — skipping duplicate lookup.)",
            "",
        )
    if op == "scratchpad":
        return (
            f"(Noted in working scratchpad: {note}.)",
            "With that noted, ",
        )
    if not items:
        return (
            f"(Checked memory for {note or op}, nothing additional came up.)",
            "Okay, continuing without extra memory notes, ",
        )

    budget_tokens = min(max_tokens, 160) if small_model_safe else max_tokens
    neighbor_budget = max(1200, budget_tokens * 4)
    header = f"(Recalling from memory — {note or op}:"
    lines: list[str] = [header]
    neighbor_used = 0

    for idx, it in enumerate(items):
        title = _clean_single_line(it.title)
        content = _clean_single_line(it.content)
        line = f"- #{it.id} [{it.region}]: {title} — {content}"
        if op == "walk" and idx == 0:
            # Explicit [walk #ID] requests the full untruncated root memory.
            lines.append(line)
            continue
        per_item_limit = 1200 if not small_model_safe else 400
        if len(line) > per_item_limit:
            line = line[: per_item_limit - 3].rstrip() + "..."
        if neighbor_used + len(line) + 1 > neighbor_budget:
            if idx == 0:
                avail = max(40, neighbor_budget - 5)
                lines.append(line[:avail].rstrip() + "...")
            break
        lines.append(line)
        neighbor_used += len(line) + 1

    return "\n".join(lines) + ")", ""

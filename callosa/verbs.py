from __future__ import annotations

import re
from callosa.models import MemoryItem, VerbCall

VALID_OPS = {"recall", "walk", "lineage", "tensions", "bridge", "scratchpad"}

# Lenient parser supporting double-quoted, single-quoted, or unquoted attributes for sub-3B resilience
BRAIN_TAG_RE = re.compile(r"<brain\s+([^>]*?)/?>", re.IGNORECASE | re.DOTALL)
ATTR_RE = re.compile(
    r"""([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`/]+))"""
)


def parse_verb_tag(text: str) -> VerbCall | None:
    """Extract the latest <brain .../> tag if present at the end or inside a chunk."""
    matches = list(BRAIN_TAG_RE.finditer(text))
    if not matches:
        return None
    last = matches[-1]
    attr_blob = last.group(1)
    attrs: dict[str, str] = {}
    for m in ATTR_RE.finditer(attr_blob):
        key = m.group(1).lower()
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4) or "")
        attrs[key] = val.strip()
    op = attrs.pop("op", "").lower()
    if op not in VALID_OPS:
        return None
    return VerbCall(op=op, attrs=attrs, raw_tag=last.group(0))  # type: ignore[arg-type]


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
    expand_hint = (
        f' [... truncated; emit <brain op="walk" id="{item.id}" /> '
        f'or <brain op="recall" query="..." /> for full record]'
    )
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

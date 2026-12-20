from __future__ import annotations

import re
import time
from callosa.config import MonitorConfig
from callosa.locira_bridge import LociraBridge
from callosa.models import Candidate
from callosa.working_memory import WorkingMemory

DELIMITER_RE = re.compile(r"[.?!\n;:]\s*$")
_OPEN_SUPPRESS_RE = re.compile(r"<(intuition|mem|brain)\b", re.IGNORECASE)
_CLOSE_INTUITION_RE = re.compile(r"</intuition\s*>", re.IGNORECASE)
_CLOSE_MEM_RE = re.compile(r"</mem\s*>", re.IGNORECASE)
_SELF_CLOSE_TAG_RE = re.compile(r"<(?:mem|brain)\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_PARTIAL_OPEN_RE = re.compile(r"<(?:i(?:n(?:t(?:u(?:i(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?|m(?:e(?:m)?)?|b(?:r(?:a(?:i(?:n)?)?)?)?)?$", re.IGNORECASE)
_AGENT_TOOL_NOISE_RE = re.compile(
    r"\b(?:write_file|read_file|patch_file|search_files|list_files|execute_code|"
    r"memory_recall|memory_remember|memory_lesson_add|memory_lesson_outcome|apply_patch|run_command)\b",
    re.IGNORECASE,
)
_BRACKET_VERB_NOISE_RE = re.compile(
    r"\[(?:walk|lineage|recall|tensions|bridge)\b[^\]]*\]",
    re.IGNORECASE,
)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_HEREDOC_QUOTED_RE = re.compile(r"<<-?\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*$")
_HEREDOC_UPPER_RE = re.compile(
    r"<<-?\s*(EOF|END|PY|PYTHON|SH|BASH|SQL|JSON|YAML|TXT|CODE|SCRIPT|HEREDOC)\s*$"
)
_MD_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])\s+[A-Za-z]")
_CODE_STMT_RE = re.compile(
    r"^[ \t]*(?:import |from \S+ import |def |class |return\b|for .+ in |while |"
    r"elif |else:\s*$|try:\s*$|except\b|finally:\s*$|with .+ as |print\(|"
    r"assert |raise |#include\b|using namespace\b|cd /\S|python3?\s+-)"
)
_STRONG_SINGLE_CODE_RE = re.compile(
    r"^[ \t]*(?:def |class |import |from \S+ import |for .+ in .+:|print\(|assert )"
)
_ASSIGN_LINE_RE = re.compile(
    r"^[ \t]*[A-Za-z_][A-Za-z0-9_.\[\]]*\s*(?:[+\-*/|&]?=)(?!=)\s*\S"
)
_CODE_PUNCT_RE = re.compile(r"[\[\]{}();=]")
_SAFE_BOUNDARY_RE = re.compile(r"(?:[.?!][\"'\)\]]*|\n\n)[ \t]*$")
BOILERPLATE_PREFIXES = (
    "let me think",
    "let's think",
    "okay, let's see",
    "hmm,",
)


def _has_unbalanced_delims(text: str, *, include_backticks: bool = False) -> bool:
    for open_ch, close_ch in (("(", ")"), ("[", "]"), ("{", "}")):
        if text.count(open_ch) != text.count(close_ch):
            return True
    if include_backticks and (text.count("`") % 2 == 1):
        return True
    return False


class CodeContextTracker:
    """Incrementally tracks open Markdown code fences and shell heredocs in streamed text."""

    def __init__(self) -> None:
        self._line_buf: str = ""
        self._fence_char: str | None = None
        self._fence_len: int = 0
        self._heredoc_delim: str | None = None

    def reset(self) -> None:
        self._line_buf = ""
        self._fence_char = None
        self._fence_len = 0
        self._heredoc_delim = None

    def _starts_unclosed_fence(self, line: str) -> tuple[str, int] | None:
        m = _FENCE_OPEN_RE.match(line)
        if not m:
            return None
        marker, rest = m.group(1), m.group(2)
        fchar, flen = marker[0], len(marker)
        # Do not lock on inline same-line fences like ```code```
        if re.search(re.escape(fchar) + rf"{{{flen},}}", rest):
            return None
        return fchar, flen

    def _process_completed_line(self, line: str) -> None:
        if self._fence_char is not None:
            close_re = re.compile(
                rf"^[ \t]*{re.escape(self._fence_char)}{{{self._fence_len},}}[ \t]*$"
            )
            if close_re.match(line):
                self._fence_char = None
                self._fence_len = 0
            return

        if self._heredoc_delim is not None:
            if re.match(rf"^[ \t]*{re.escape(self._heredoc_delim)}[ \t]*$", line):
                self._heredoc_delim = None
            return

        fence = self._starts_unclosed_fence(line)
        if fence is not None:
            self._fence_char, self._fence_len = fence
            return

        m_hd = _HEREDOC_QUOTED_RE.search(line) or _HEREDOC_UPPER_RE.search(line)
        if m_hd:
            self._heredoc_delim = m_hd.group(1)

    @property
    def in_code(self) -> bool:
        if self._fence_char is not None or self._heredoc_delim is not None:
            return True
        return self._starts_unclosed_fence(self._line_buf) is not None

    def feed(self, chunk: str) -> bool:
        if not chunk:
            return self.in_code
        parts = (self._line_buf + chunk).split("\n")
        for completed in parts[:-1]:
            self._process_completed_line(completed)
        self._line_buf = parts[-1]
        return self.in_code

    def feed_prose(self, chunk: str) -> tuple[str, bool]:
        """Update tracker line-by-line and return (prose_text, saw_code_or_now_in_code)."""
        if not chunk:
            return "", self.in_code
        prose_parts: list[str] = []
        saw_code = self.in_code
        for seg in chunk.splitlines(keepends=True):
            has_nl = seg.endswith("\n")
            text = seg[:-1] if has_nl else seg
            if self._fence_char is not None or self._heredoc_delim is not None:
                saw_code = True
                if has_nl:
                    self._process_completed_line(self._line_buf + text)
                    self._line_buf = ""
                else:
                    self._line_buf += text
                continue
            combined = self._line_buf + text
            if self._starts_unclosed_fence(combined) is not None:
                saw_code = True
                if has_nl:
                    self._process_completed_line(combined)
                    self._line_buf = ""
                else:
                    self._line_buf = combined
                continue
            if has_nl:
                self._process_completed_line(combined)
                self._line_buf = ""
                if self._heredoc_delim is not None:
                    saw_code = True
                    continue
                prose_parts.append(seg)
            else:
                self._line_buf = combined
                prose_parts.append(seg)
        if self.in_code:
            saw_code = True
        return "".join(prose_parts), saw_code


def is_in_code_context(text: str) -> bool:
    """Return True if text currently ends inside an open fenced code block or shell heredoc."""
    tracker = CodeContextTracker()
    tracker.feed(text)
    return tracker.in_code


def is_code_line(line: str) -> bool:
    """Heuristic check for whether a single line looks like source code rather than prose."""
    if not line or not line.strip():
        return False
    if _MD_LIST_ITEM_RE.match(line):
        return False
    if line.startswith("\t") or line.startswith("    "):
        return True
    if _CODE_STMT_RE.match(line):
        return True
    if _ASSIGN_LINE_RE.match(line):
        return True
    s = line.strip()
    if s.endswith(("{", "}", ";", "):", "],", "},")) or s.startswith(("}", "]", ")")):
        return True
    non_ws = sum(1 for ch in s if not ch.isspace())
    if non_ws > 0:
        punct = len(_CODE_PUNCT_RE.findall(s))
        if punct >= 5 and (punct / non_ws) >= 0.18:
            return True
    return False


def is_code_like_clause(clause: str) -> bool:
    """Return True if a flushed monitor clause is predominantly source code."""
    lines = [ln for ln in clause.splitlines() if ln.strip()]
    if not lines:
        return False
    if len(lines) >= 2:
        code_count = sum(1 for ln in lines if is_code_line(ln))
        return code_count * 2 >= len(lines)
    line = lines[0]
    if _STRONG_SINGLE_CODE_RE.match(line):
        return True
    if _has_unbalanced_delims(line) and is_code_line(line):
        return True
    return False


def at_safe_injection_boundary(text: str, allow_newline_fallback: bool = False) -> bool:
    """Return True only when streamed reasoning ends at a clean prose boundary outside code syntax."""
    if not text:
        return False
    tail = text[-400:]
    if not (_SAFE_BOUNDARY_RE.search(tail) or (allow_newline_fallback and tail.endswith("\n"))):
        return False
    last_line = ""
    for ln in reversed(tail.splitlines()):
        if ln.strip():
            last_line = ln
            break
    if not last_line:
        return True
    if is_code_line(last_line):
        return False
    if _has_unbalanced_delims(last_line, include_backticks=True):
        return False
    return True


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


class SubconsciousMonitor:
    """Watches streamed <think> tokens, flushes discrete clauses, and builds entity-grounded queries."""

    def __init__(self, config: MonitorConfig, bridge: LociraBridge, top_k: int = 6) -> None:
        self.config = config
        self.bridge = bridge
        self.top_k = top_k
        self._buffer: str = ""
        self._suppress_tag: str | None = None
        self._pending_open: str = ""

    def reset(self) -> None:
        self._buffer = ""
        self._suppress_tag = None
        self._pending_open = ""

    def discard_buffer(self) -> None:
        """Clear accumulated clause tokens without dropping tag-suppression state."""
        self._buffer = ""

    def _filter_injected_tags(self, chunk: str) -> str:
        """Strip <intuition>, <mem>, and <brain/> blocks (even when split across chunks)."""
        text = self._pending_open + chunk
        self._pending_open = ""
        kept: list[str] = []

        while text:
            if self._suppress_tag is not None:
                if self._suppress_tag == "intuition":
                    m_close = _CLOSE_INTUITION_RE.search(text)
                    if m_close:
                        text = text[m_close.end() :]
                        self._suppress_tag = None
                        continue
                    if len(text) > 12:
                        self._pending_open = text[-12:]
                    else:
                        self._pending_open = text
                    break
                if self._suppress_tag == "mem":
                    m_close = _CLOSE_MEM_RE.search(text)
                    if m_close:
                        text = text[m_close.end() :]
                        self._suppress_tag = None
                        continue
                    if len(text) > 7:
                        self._pending_open = text[-7:]
                    else:
                        self._pending_open = text
                    break
                if self._suppress_tag == "brain":
                    end_idx = text.find("/>")
                    if end_idx >= 0:
                        text = text[end_idx + 2 :]
                        self._suppress_tag = None
                        continue
                    if len(text) > 2:
                        self._pending_open = text[-2:]
                    else:
                        self._pending_open = text
                    break

            m_open = _OPEN_SUPPRESS_RE.search(text)
            if not m_open:
                m_partial = _PARTIAL_OPEN_RE.search(text)
                if m_partial:
                    kept.append(text[: m_partial.start()])
                    self._pending_open = m_partial.group(0)
                else:
                    kept.append(text)
                break

            kept.append(text[: m_open.start()])
            rest = text[m_open.start() :]
            tag_name = m_open.group(1).lower()
            if tag_name in {"mem", "brain"}:
                m_sc = _SELF_CLOSE_TAG_RE.match(rest)
                if m_sc:
                    text = rest[m_sc.end() :]
                    continue
            self._suppress_tag = tag_name
            text = rest[len(m_open.group(0)) :]

        return "".join(kept)

    def build_grounded_query(self, clause: str, wm: WorkingMemory) -> str:
        no_verbs = _BRACKET_VERB_NOISE_RE.sub(" ", clause or "")
        cleaned_clause = re.sub(r"\s+", " ", _AGENT_TOOL_NOISE_RE.sub(" ", no_verbs)).strip()
        anchors = wm.entity_anchors[: self.config.max_entity_anchors]
        if not anchors:
            return cleaned_clause
        return f"{cleaned_clause} [ctx: {', '.join(anchors)}]"

    def push_chunk(self, chunk: str) -> str | None:
        """Append streamed tokens; return a completed thought clause when flush criteria trigger."""
        clean_chunk = self._filter_injected_tags(chunk)
        if not clean_chunk:
            return None
        self._buffer += clean_chunk
        stripped = self._buffer.strip()
        if not stripped:
            return None
        tok_count = estimate_tokens(stripped)
        if tok_count >= self.config.min_clause_tokens and DELIMITER_RE.search(stripped):
            self._buffer = ""
            return stripped
        if tok_count >= self.config.max_window_tokens:
            self._buffer = ""
            return stripped
        return None

    async def scan_clause(
        self,
        clause: str,
        wm: WorkingMemory,
    ) -> tuple[str, list[Candidate], float]:
        """Run fast CPU scan against Locira for a completed clause."""
        low = clause.strip().lower()
        if any(low == bp or (low.startswith(bp) and len(low) < 28) for bp in BOILERPLATE_PREFIXES):
            return clause, [], 0.0
        q_t = self.build_grounded_query(clause, wm)
        t0 = time.perf_counter()
        candidates = await self.bridge.subconscious_scan(
            query=q_t,
            brains=wm.mounted_brains,
            top_k=self.top_k,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return q_t, candidates, elapsed_ms

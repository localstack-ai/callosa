"""Standalone Python reference copy of the CPU-only Neural Thalamus Coordinator.

Synced with `callosa/thalamus.py` on branch `v1` (Callosa v2.0.0 Python runtime) and kept
self-contained on `main` (Callosa v2.1.0 Rust runtime) so `thalamus_training/` scripts and
tests run without checking out `v1`.

Zero GPU VRAM required. Controlled behind `[thalamus]` (`mode = "off" | "shadow" | "tier1" | "tier2" | "cascade"`).
Imports heavy numeric/ONNX dependencies lazily so `mode = "off"` adds zero extra dependencies.
"""
from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import math
import os
import pathlib
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

ACTION_NAMES: dict[int, str] = {
    0: "SKIP_IRRELEVANT",
    1: "SKIP_COMPLIANT_OR_REDUNDANT",
    2: "INJECT_NOW",
}

_BOILERPLATE_RE = re.compile(
    r"\b(?:TRIGGER|FAILURE|FIX|VERIFY|CAUSE|SYMPTOM|RULE)\s*:|#\d+\b",
    re.IGNORECASE,
)

_DEFAULT_LLAMA_SERVER_FALLBACK = ""
_DEFAULT_LLAMA_SERVER_BIN = _DEFAULT_LLAMA_SERVER_FALLBACK
_TIER2_STOP = ["<|im_end|>", "\n\n"]


def _softmax(logits: list[float], temp: float = 1.0) -> tuple[float, float, float]:
    t = max(float(temp), 1e-4)
    scaled = [float(x) / t for x in logits]
    m = max(scaled)
    exps = [math.exp(max(-60.0, x - m)) for x in scaled]
    s = sum(exps) or 1.0
    probs = [e / s for e in exps]
    while len(probs) < 3:
        probs.append(0.0)
    return (float(probs[0]), float(probs[1]), float(probs[2]))


def _sigmoid_scalar(x: float, temp: float = 1.0) -> float:
    t = max(float(temp), 1e-4)
    z = max(-40.0, min(40.0, float(x) / t))
    return float(1.0 / (1.0 + math.exp(-z)))


def _resolve_llama_server_bin(explicit: str | pathlib.Path = "") -> pathlib.Path | None:
    if explicit:
        p = pathlib.Path(explicit)
        if p.exists():
            return p
    env_bin = os.environ.get("CALLOSA_LLAMA_SERVER_BIN", "").strip()
    if env_bin:
        p = pathlib.Path(env_bin)
        if p.exists():
            return p
    found = shutil.which("llama-server")
    if found:
        return pathlib.Path(found)
    home = pathlib.Path.home()
    for fallback in (
        home / "src" / "llama.cpp" / "build-rocm" / "bin" / "llama-server",
        home / "src" / "llama.cpp" / "build" / "bin" / "llama-server",
        pathlib.Path("/usr/local/bin/llama-server"),
        pathlib.Path("/usr/bin/llama-server"),
    ):
        if fallback.exists():
            return fallback
    return None


def format_tier1_input(
    task_goal: str,
    clause: str,
    region: str,
    title: str,
    content: str,
) -> str:
    """Exact Track 1 input serialization used during training & offline eval."""
    tg = re.sub(r"\s+", " ", (task_goal or "").strip())[:240]
    th = re.sub(r"\s+", " ", (clause or "").strip())[:450]
    ti = re.sub(r"\s+", " ", (title or "").strip())[:160]
    co = re.sub(r"\s+", " ", (content or "").strip())[:700]
    return f"TASK: {tg} | THINK: {th} [SEP] MEM ({region}): {ti} — {co}"


def format_tier2_prompt(
    task_goal: str,
    clause: str,
    region: str,
    title: str,
    content: str,
) -> str:
    """Exact Track 2 prompt ending in '\\nDECISION:\\n' (no trailing space)."""
    tg = re.sub(r"\s+", " ", (task_goal or "").strip())[:240]
    th = re.sub(r"\s+", " ", (clause or "").strip())[:450]
    ti = re.sub(r"\s+", " ", (title or "").strip())[:160]
    co = re.sub(r"\s+", " ", (content or "").strip())[:700]
    return (
        "You are Callosa Tier 2 Thalamus. Emit EXACTLY ONE line:\n"
        "- SKIP\n"
        "- INJECT: <one conversational first-person sentence <= 35 tokens grounded in THINK, no IDs or TRIGGER/FIX labels>\n"
        "- WRAP_UP: <one concise nudge <= 25 tokens to stop overthinking and execute/verify>\n\n"
        f"TASK: {tg}\n"
        f"THINK: {th}\n"
        f"MEM ({region}): {ti} — {co}\n"
        "DECISION:\n"
    )


class ThalamusConfig(BaseModel):
    """Configuration block for `[thalamus]` in `configs/default.toml` / `configs/neural_thalamus.toml`."""

    mode: Literal["off", "shadow", "tier1", "tier2", "cascade"] = "off"
    tier1_bundle_path: str = ""
    tier1_threads: int = Field(default=4, ge=1, le=16)
    # Universal Round 2/3 default (low FP across Qwen4/Inkling/Mistral-5; use 0.35 for terse Inkling clauses).
    tier1_tau_inject: float = Field(default=0.45, ge=0.05, le=0.95)
    tier1_tau_loop: float = Field(default=0.65, ge=0.05, le=0.95)
    tier1_prefilter_ratio: float = Field(default=0.35, ge=0.0, le=2.0)
    tier1_top_k: int = Field(default=3, ge=1, le=10)
    tier1_timeout_ms: float = Field(default=60.0, ge=5.0, le=5000.0)
    loop_min_streak: int = Field(default=2, ge=1, le=10)
    loop_min_clause: int = Field(default=5, ge=1, le=50)
    tier2_gguf_path: str = ""
    tier2_server_url: str = ""
    tier2_llama_server_bin: str = ""
    tier2_ctx_size: int = Field(default=2048, ge=512, le=8192)
    tier2_cache_reuse: int = Field(default=0, ge=0, le=512)
    tier2_tau_inject: float | None = Field(default=0.35, ge=0.01, le=0.99)
    tier2_tau_wrap_up: float | None = Field(default=None, ge=0.01, le=0.99)
    tier2_literal_fallback: bool = True
    tier2_threads: int = Field(default=8, ge=1, le=32)
    # Tier 2 qwen3-0.6b-Q8_0 FIRE p50 is ~932 ms on Ryzen 9 9950X CPU.
    tier2_timeout_ms: float = Field(default=1200.0, ge=50.0, le=10000.0)
    fallback_to_heuristic: bool = True


@dataclass(frozen=True)
class ThalamusCandidateInput:
    """Minimal adapter struct decoupling Thalamus scoring from `callosa.models.Candidate`."""

    memory_id: int
    brain: str
    region: str
    title: str
    content: str
    normalized_ratio: float
    raw_ref: Any = None


@dataclass
class ThalamusScore:
    candidate: ThalamusCandidateInput
    action_probs: tuple[float, float, float]  # (P_irrel, P_compliant, P_inject)
    action_label: int
    loop_prob: float
    loop_flag: bool
    latency_ms: float

    @property
    def p_inject(self) -> float:
        return self.action_probs[2]

    @property
    def action_name(self) -> str:
        return ACTION_NAMES.get(self.action_label, "SKIP_IRRELEVANT")


@dataclass
class ThalamusDecision:
    mode: str
    fire: bool
    reason: str
    winner: ThalamusCandidateInput | None = None
    top_score: ThalamusScore | None = None
    distilled_whisper: str | None = None
    wrap_up_nudge: str | None = None
    tier2_decision: str | None = None
    loop_streak: int = 0
    total_latency_ms: float = 0.0
    fallback_used: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_telemetry(self) -> dict[str, Any]:
        """Additive keys suitable for `subconscious_scan` JSONL events."""
        out: dict[str, Any] = {
            "thalamus_mode": self.mode,
            "thalamus_fire": self.fire,
            "thalamus_reason": self.reason,
            "thalamus_latency_ms": round(self.total_latency_ms, 3),
            "thalamus_loop_streak": self.loop_streak,
            "thalamus_fallback": self.fallback_used,
        }
        if self.top_score is not None:
            out["thalamus_action"] = self.top_score.action_name
            out["thalamus_p_irrel"] = round(self.top_score.action_probs[0], 4)
            out["thalamus_p_compliant"] = round(self.top_score.action_probs[1], 4)
            out["thalamus_p_inject"] = round(self.top_score.action_probs[2], 4)
            out["thalamus_loop_prob"] = round(self.top_score.loop_prob, 4)
            out["thalamus_top_id"] = self.top_score.candidate.memory_id
            out["thalamus_top_brain"] = self.top_score.candidate.brain
        if self.tier2_decision is not None:
            out["thalamus_t2_decision"] = self.tier2_decision
        if self.distilled_whisper:
            out["thalamus_whisper_len_words"] = len(self.distilled_whisper.split())
        if self.wrap_up_nudge:
            out["thalamus_wrap_up"] = self.wrap_up_nudge
        if self.error:
            out["thalamus_error"] = self.error[:160]
        if "literal_fallback_used" in self.extra:
            out["thalamus_literal_fallback"] = bool(self.extra["literal_fallback_used"])
        if self.extra.get("missing_literals"):
            out["thalamus_missing_literals"] = list(self.extra["missing_literals"])
        return out


_CRITICAL_BACKTICK_RE = re.compile(r"`([^`\n]{2,64})`")
_CRITICAL_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]{2,}\b")
_CRITICAL_HEADER_RE = re.compile(r"\bX-[A-Za-z0-9-]{3,}(?:\s*:\s*[A-Za-z0-9._-]+)?")
_CRITICAL_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]+")
_CRITICAL_ENV_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}(?:=[A-Za-z0-9_.:/-]+)?\b")
_CRITICAL_LIST_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+){1,6}\s*\]")
_CRITICAL_PORT_RE = re.compile(r"\bport\s+(\d{2,5})\b", re.IGNORECASE)
_CRITICAL_STRUCT_RE = re.compile(r"'<[A-Za-z0-9]+>'|\"<[A-Za-z0-9]+>\"")
_CRITICAL_SKIP_ENV = frozenset({
    "TRIGGER", "FAILURE", "FIX", "VERIFY", "CAUSE", "SYMPTOM", "RULE", "CHECK",
    "LESSON", "SOLUTION", "HTTP", "JSON", "API", "SQL", "CPU", "GPU", "RAM", "UTC",
    "OK", "ID", "PID", "EOF", "NULL", "NOT", "AND", "WHERE", "FROM", "SELECT",
    "GROUP", "ORDER", "DELETE", "INSERT", "UPDATE", "ON", "OFF", "TRUE", "FALSE",
    "SKIP", "INJECT", "WRAP", "WRAP_UP", "SDK", "CLI", "URL", "URI", "SHA", "HMAC",
    "UTF", "ASCII", "TLS", "SSL", "SSH", "CGI", "HTML", "XML", "CSV", "YAML", "TOML",
})


def extract_critical_literals(text: str) -> list[str]:
    """Extract exact technical literals (hex, headers, paths, env vars, ports, numeric lists) from a memory."""
    raw = text or ""
    found: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.strip().strip(".,;:'\"")
        if len(clean) < 2:
            return
        key = clean.lower()
        if key in seen:
            return
        seen.add(key)
        found.append(clean)

    for m in _CRITICAL_HEX_RE.finditer(raw):
        _add(m.group(0))
    for m in _CRITICAL_HEADER_RE.finditer(raw):
        _add(m.group(0))
    for m in _CRITICAL_LIST_RE.finditer(raw):
        _add(m.group(0))
    for m in _CRITICAL_PORT_RE.finditer(raw):
        _add(m.group(1))
    for m in _CRITICAL_PATH_RE.finditer(raw):
        p = m.group(0)
        if not p.startswith("//") and len(p) >= 6:
            _add(p)
    for m in _CRITICAL_STRUCT_RE.finditer(raw):
        _add(m.group(0).strip("'\""))
    for m in _CRITICAL_ENV_RE.finditer(raw):
        tok = m.group(0)
        base = tok.split("=", 1)[0]
        if base in _CRITICAL_SKIP_ENV and "=" not in tok:
            continue
        if len(base) >= 3:
            _add(tok)
    for m in _CRITICAL_BACKTICK_RE.finditer(raw):
        bt = m.group(1).strip()
        if any(ch in bt for ch in ("=", "_", "/", "-", ":", "<", ">", "(", "[")) and len(bt.split()) <= 4:
            _add(bt)
    return found[:10]


def check_literal_preservation(cand: ThalamusCandidateInput, whisper: str) -> tuple[bool, list[str]]:
    """Return (all_preserved, missing_literals) verifying a distilled whisper keeps exact critical literals."""
    src = f"{cand.title} {cand.content}"
    m_fix = re.search(r"\b(?:FIX|SOLUTION|RULE)\s*:(.*)", src, re.IGNORECASE | re.DOTALL)
    check_src = m_fix.group(1) if m_fix else src
    literals = extract_critical_literals(check_src)
    if not literals:
        return True, []
    w_low = (whisper or "").lower()
    w_norm = re.sub(r"\s+", "", w_low)
    missing: list[str] = []
    for lit in literals:
        l_low = lit.lower()
        l_norm = re.sub(r"\s+", "", l_low)
        if l_low in w_low or l_norm in w_norm:
            continue
        if ":" in l_low and ":" not in w_low:
            missing.append(lit)
            continue
        missing.append(lit)
    return len(missing) == 0, missing


def _load_tokenizer(bundle_dir: pathlib.Path, max_length: int):
    """Supports both `tokenizers < 1.0` and `tokenizers 1.0.0` `CompiledTokenizer`."""
    import numpy as np

    try:
        from tokenizers import Tokenizer

        tok_json = bundle_dir / "tokenizer.json"
        if tok_json.exists():
            tok = Tokenizer.from_file(str(tok_json))
            if hasattr(tok, "enable_truncation"):
                tok.enable_truncation(max_length=max_length)
                tok.enable_padding(length=None)
                runner = tok
                backend = "tokenizers.Tokenizer"
            else:
                from tokenizers import Truncation

                tok.truncation = Truncation(max_length=max_length, strategy="longest_first", direction="right")
                tok.padding = None
                runner = tok.compile()
                backend = "tokenizers.CompiledTokenizer"

            def encode_fn(text: str) -> tuple[Any, Any]:
                enc = runner.encode(text)
                return np.asarray([enc.ids], dtype=np.int64), np.asarray([enc.attention_mask], dtype=np.int64)

            return encode_fn, backend
    except ImportError:
        pass

    cfg_path = bundle_dir / "thalamus_config.json"
    hf_id = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("hf_id", "")) if cfg_path.exists() else ""
    if "deberta" in hf_id.lower() or (bundle_dir / "spm.model").exists():
        from transformers import DebertaV2Tokenizer

        tok = DebertaV2Tokenizer.from_pretrained(str(bundle_dir))
        backend = "transformers.DebertaV2Tokenizer"
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(bundle_dir))
        backend = "transformers.AutoTokenizer"

    def encode_fn(text: str) -> tuple[Any, Any]:
        enc = tok(text, truncation=True, max_length=max_length, return_tensors="np")
        return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)

    return encode_fn, backend


class Tier1OnnxScorer:
    """Lazy thread-safe CPU INT8 ONNX dual-head cross-encoder."""

    def __init__(
        self,
        bundle_path: str | pathlib.Path,
        threads: int = 4,
        tau_inject_override: float | None = None,
        tau_loop_override: float | None = None,
    ) -> None:
        self.bundle_path = pathlib.Path(bundle_path)
        self.threads = int(threads)
        self.tau_inject_override = tau_inject_override
        self.tau_loop_override = tau_loop_override
        self._lock = threading.Lock()
        self._loaded = False
        self._td: tempfile.TemporaryDirectory[str] | None = None
        self._sess: Any = None
        self._encode_fn: Any = None
        self._in_names: set[str] = set()
        self.action_temperature: float = 1.0
        self.loop_temperature: float = 1.0
        self.tau_inject: float = 0.45
        self.tau_loop: float = 0.65
        self.max_length: int = 384
        self.tokenizer_backend: str = ""

    def load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import onnxruntime as ort

            if not self.bundle_path.exists():
                raise FileNotFoundError(f"Tier 1 bundle not found: {self.bundle_path}")

            if self.bundle_path.is_dir():
                bdir = self.bundle_path
            else:
                self._td = tempfile.TemporaryDirectory(prefix="callosa_t1_rt_")
                with zipfile.ZipFile(self.bundle_path, "r") as zf:
                    zf.extractall(self._td.name)
                bdir = pathlib.Path(self._td.name)
                atexit.register(self.close)

            cfg_path = bdir / "thalamus_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            self.max_length = int(cfg.get("max_length", 384))
            self.action_temperature = float(cfg.get("action_temperature", 1.0))
            self.loop_temperature = float(cfg.get("loop_temperature", 1.0))
            self.tau_inject = (
                float(self.tau_inject_override)
                if self.tau_inject_override is not None
                else float(cfg.get("tau_inject", 0.45))
            )
            self.tau_loop = (
                float(self.tau_loop_override)
                if self.tau_loop_override is not None
                else float(cfg.get("tau_loop", 0.65))
            )

            self._encode_fn, self.tokenizer_backend = _load_tokenizer(bdir, max_length=self.max_length)
            model_path = bdir / "model.onnx"
            if not model_path.exists():
                raise FileNotFoundError(f"model.onnx missing in {bdir}")

            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
            self._in_names = {inp.name for inp in self._sess.get_inputs()}
            self._loaded = True

    def close(self) -> None:
        if self._td is not None:
            try:
                self._td.cleanup()
            except Exception:
                pass
            self._td = None

    def score_one(self, task_goal: str, clause: str, cand: ThalamusCandidateInput) -> ThalamusScore:
        import numpy as np

        self.load()
        text = format_tier1_input(task_goal, clause, cand.region, cand.title, cand.content)
        t0 = time.perf_counter()
        ids, mask = self._encode_fn(text)
        feeds: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._in_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        outs = self._sess.run(None, feeds)
        ms = (time.perf_counter() - t0) * 1000.0

        a_logits = [float(x) for x in np.asarray(outs[0])[0].tolist()]
        l_logit = float(np.asarray(outs[1]).reshape(-1)[0])
        a_probs = _softmax(a_logits, self.action_temperature)
        l_prob = _sigmoid_scalar(l_logit, self.loop_temperature)

        pred_a = 2 if a_probs[2] >= self.tau_inject else (0 if a_probs[0] >= a_probs[1] else 1)
        pred_l = l_prob >= self.tau_loop
        return ThalamusScore(
            candidate=cand,
            action_probs=a_probs,
            action_label=pred_a,
            loop_prob=l_prob,
            loop_flag=pred_l,
            latency_ms=ms,
        )

    def score_candidates(
        self,
        task_goal: str,
        clause: str,
        candidates: list[ThalamusCandidateInput],
        top_k: int = 3,
    ) -> list[ThalamusScore]:
        subset = sorted(candidates, key=lambda c: c.normalized_ratio, reverse=True)[: max(1, top_k)]
        return [self.score_one(task_goal, clause, c) for c in subset]


def parse_tier2_output(raw: str) -> tuple[str, str | None]:
    """Parses strict Tier 2 output line and rejects boilerplate/ID leaks."""
    text = (raw or "").strip()
    if not text:
        return "OTHER", None
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if first_line.upper() == "SKIP" or first_line.upper().startswith("SKIP "):
        return "SKIP", None
    if first_line.startswith("INJECT:"):
        msg = first_line[len("INJECT:"):].strip().strip('"\' ')
        if not msg or _BOILERPLATE_RE.search(msg) or len(msg.split()) > 40:
            return "REJECTED_BOILERPLATE", None
        return "INJECT", msg
    if first_line.startswith("WRAP_UP:"):
        msg = first_line[len("WRAP_UP:"):].strip().strip('"\' ')
        if not msg or _BOILERPLATE_RE.search(msg) or len(msg.split()) > 30:
            return "REJECTED_BOILERPLATE", None
        return "WRAP_UP", msg
    return "OTHER", None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _extract_tier2_first_tok_probs(cp_list: list[dict[str, Any]]) -> dict[str, float]:
    """Extracts first-token P(SKIP), P(INJECT), P(WRAP_UP) from llama-server top_logprobs.

    Verified Qwen3 BPE first tokens: 'SKIP' (id 91799), 'IN' (id 687), 'WR' (id 17925).
    """
    if not cp_list:
        return {"p_skip": 0.0, "p_inject": 0.0, "p_wrap_up": 0.0}
    first = cp_list[0] or {}
    entries = first.get("top_logprobs") or first.get("top_probs") or first.get("probs") or []
    p_skip = p_inj = p_wrap = 0.0
    for e in entries:
        tok = str(e.get("token") if "token" in e else e.get("tok_str", ""))
        if "prob" in e:
            prob = float(e["prob"])
        elif "logprob" in e:
            prob = float(math.exp(max(-50.0, float(e["logprob"]))))
        else:
            prob = 0.0
        u = tok.strip().upper()
        if tok == "SKIP" or u == "SKIP":
            p_skip += prob
        elif tok == "IN" or u in ("IN", "INJECT", "INJ", "INJE", "INJECT:"):
            p_inj += prob
        elif tok == "WR" or u in ("WR", "WRAP", "WRAP_"):
            p_wrap += prob
    return {
        "p_skip": round(p_skip, 6),
        "p_inject": round(p_inj, 6),
        "p_wrap_up": round(p_wrap, 6),
    }


class Tier2GgufDistiller:
    """CPU-only Track 2 GGUF distiller (HTTP llama-server, managed llama-server, or llama_cpp)."""

    def __init__(
        self,
        gguf_path: str | pathlib.Path = "",
        threads: int = 8,
        *,
        server_url: str = "",
        llama_server_bin: str | pathlib.Path = "",
        ctx_size: int = 2048,
        cache_reuse: int = 0,
        tau_inject: float | None = None,
        tau_wrap_up: float | None = None,
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.gguf_path = pathlib.Path(gguf_path) if gguf_path else pathlib.Path("")
        self.threads = int(threads)
        self.server_url = (server_url or "").rstrip("/")
        self.llama_server_bin = pathlib.Path(llama_server_bin) if llama_server_bin else pathlib.Path("")
        self.ctx_size = int(ctx_size)
        self.cache_reuse = int(cache_reuse)
        self.tau_inject = float(tau_inject) if tau_inject is not None else None
        self.tau_wrap_up = float(tau_wrap_up) if tau_wrap_up is not None else None
        self.startup_timeout_s = float(startup_timeout_s)
        self._lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._llm: Any = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_url: str = ""
        self._backend: str = ""
        self.last_meta: dict[str, Any] = {}

    def available(self) -> bool:
        if self.server_url:
            return True
        return bool(self.gguf_path) and self.gguf_path.exists()

    @property
    def backend(self) -> str:
        return self._backend

    def _wait_health(self, base_url: str, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                        if body.get("status") in ("ok", None):
                            return
            except Exception as exc:
                last_err = exc
            time.sleep(0.15)
        raise TimeoutError(f"llama-server at {base_url} failed health check within {timeout_s}s: {last_err}")

    def _start_managed_server(self, bin_path: pathlib.Path) -> str:
        if not self.gguf_path or not self.gguf_path.exists():
            raise FileNotFoundError(f"Tier 2 GGUF not found: {self.gguf_path}")
        port = _pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(bin_path),
            "-m", str(self.gguf_path),
            "-dev", "none",
            "-ngl", "0",
            "-t", str(self.threads),
            "-tb", str(self.threads),
            "-c", str(self.ctx_size),
            "-np", "1",
            "--no-webui",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if self.cache_reuse > 0:
            cmd.extend(["--cache-reuse", str(self.cache_reuse)])
        env = os.environ.copy()
        # Hard isolation: never touch ROCm/HIP or active GPU cards.
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        self._proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.close)
        try:
            self._wait_health(base_url, self.startup_timeout_s)
        except Exception:
            self.close()
            raise
        return base_url

    def _ensure_loaded(self) -> None:
        if self._backend:
            return
        with self._lock:
            if self._backend:
                return
            if self.server_url:
                self._wait_health(self.server_url, min(self.startup_timeout_s, 10.0))
                self._active_url = self.server_url
                self._backend = "llama_server_http"
                return
            resolved_bin = _resolve_llama_server_bin(self.llama_server_bin if str(self.llama_server_bin) != "." else "")
            if resolved_bin is not None:
                self._active_url = self._start_managed_server(resolved_bin)
                self._backend = "llama_server_managed"
                return
            if not self.gguf_path or not self.gguf_path.exists():
                raise FileNotFoundError(f"Tier 2 GGUF not found: {self.gguf_path}")
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=str(self.gguf_path),
                n_ctx=self.ctx_size,
                n_threads=self.threads,
                n_gpu_layers=0,
                verbose=False,
            )
            self._backend = "llama_cpp"

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._active_url = ""
        self._llm = None
        self._backend = ""

    def distill(
        self,
        task_goal: str,
        clause: str,
        cand: ThalamusCandidateInput,
    ) -> tuple[str, str | None, float]:
        with self._call_lock:
            self._ensure_loaded()
            prompt = format_tier2_prompt(task_goal, clause, cand.region, cand.title, cand.content)
            t0 = time.perf_counter()

            if self._active_url:
                def _post_completion(req_prompt: str, n_predict: int, n_probs: int = 0) -> dict[str, Any]:
                    payload: dict[str, Any] = {
                        "prompt": req_prompt,
                        "n_predict": n_predict,
                        "temperature": 0.0,
                        "cache_prompt": True,
                        "stop": list(_TIER2_STOP),
                    }
                    if n_probs > 0:
                        payload["n_probs"] = n_probs
                    req = urllib.request.Request(
                        f"{self._active_url}/completion",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=15.0) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                data = _post_completion(prompt, n_predict=72, n_probs=10)
                raw = str(data.get("content") or "")
                dec, text = parse_tier2_output(raw)
                first_probs = _extract_tier2_first_tok_probs(data.get("completion_probabilities") or [])
                calibrated_override: str | None = None
                pred_toks = int(data.get("tokens_predicted") or 0)
                cached_toks = int(data.get("tokens_cached") or 0)
                eval_toks = int(data.get("tokens_evaluated") or 0)
                timings = data.get("timings") or {}

                # Zero-cost calibration override: continue from exact KV-cached prompt + prefix header.
                if dec == "SKIP":
                    override_prefix = ""
                    if self.tau_inject is not None and first_probs["p_inject"] >= self.tau_inject:
                        override_prefix = "INJECT:"
                        calibrated_override = "INJECT"
                    elif self.tau_wrap_up is not None and first_probs["p_wrap_up"] >= self.tau_wrap_up:
                        override_prefix = "WRAP_UP:"
                        calibrated_override = "WRAP_UP"
                    if override_prefix:
                        cont = _post_completion(prompt + override_prefix, n_predict=68, n_probs=0)
                        cont_raw = str(cont.get("content") or "")
                        raw = f"{override_prefix} {cont_raw.lstrip()}"
                        dec, text = parse_tier2_output(raw)
                        pred_toks += int(cont.get("tokens_predicted") or 0)
                        cached_toks = max(cached_toks, int(cont.get("tokens_cached") or 0))
                        timings = cont.get("timings") or timings

                ms = (time.perf_counter() - t0) * 1000.0
                self.last_meta = {
                    "backend": self._backend,
                    "raw": raw,
                    "tokens_predicted": pred_toks,
                    "tokens_cached": cached_toks,
                    "tokens_evaluated": eval_toks,
                    "timings": timings,
                    "first_tok_probs": first_probs,
                    "calibrated_override": calibrated_override,
                    "latency_ms": round(ms, 3),
                }
                return dec, text, ms

            resp = self._llm(
                prompt,
                max_tokens=72,
                temperature=0.0,
                stop=list(_TIER2_STOP),
            )
            ms = (time.perf_counter() - t0) * 1000.0
            raw = str(resp["choices"][0]["text"])
            dec, text = parse_tier2_output(raw)
            self.last_meta = {
                "backend": self._backend,
                "raw": raw,
                "tokens_predicted": int((resp.get("usage") or {}).get("completion_tokens") or 0),
                "tokens_cached": 0,
                "tokens_evaluated": int((resp.get("usage") or {}).get("prompt_tokens") or 0),
                "timings": {},
                "latency_ms": round(ms, 3),
            }
            return dec, text, ms


_SHARED_BACKEND_LOCK = threading.Lock()
_SHARED_TIER1: dict[tuple[Any, ...], Tier1OnnxScorer] = {}
_SHARED_TIER2: dict[tuple[Any, ...], Tier2GgufDistiller] = {}


def get_shared_tier1(config: ThalamusConfig) -> Tier1OnnxScorer | None:
    if config.mode not in ("shadow", "tier1", "cascade") or not config.tier1_bundle_path:
        return None
    key = (
        str(pathlib.Path(config.tier1_bundle_path)),
        int(config.tier1_threads),
        float(config.tier1_tau_inject),
        float(config.tier1_tau_loop),
    )
    with _SHARED_BACKEND_LOCK:
        scorer = _SHARED_TIER1.get(key)
        if scorer is None:
            scorer = Tier1OnnxScorer(
                config.tier1_bundle_path,
                threads=config.tier1_threads,
                tau_inject_override=config.tier1_tau_inject,
                tau_loop_override=config.tier1_tau_loop,
            )
            _SHARED_TIER1[key] = scorer
        return scorer


def get_shared_tier2(config: ThalamusConfig) -> Tier2GgufDistiller | None:
    if config.mode not in ("tier2", "cascade") or not (config.tier2_gguf_path or config.tier2_server_url):
        return None
    key = (
        str(config.tier2_gguf_path),
        str(config.tier2_server_url).rstrip("/"),
        str(config.tier2_llama_server_bin),
        int(config.tier2_threads),
        int(config.tier2_ctx_size),
        int(config.tier2_cache_reuse),
        config.tier2_tau_inject,
        config.tier2_tau_wrap_up,
    )
    with _SHARED_BACKEND_LOCK:
        distiller = _SHARED_TIER2.get(key)
        if distiller is None:
            distiller = Tier2GgufDistiller(
                config.tier2_gguf_path,
                threads=config.tier2_threads,
                server_url=config.tier2_server_url,
                llama_server_bin=config.tier2_llama_server_bin,
                ctx_size=config.tier2_ctx_size,
                cache_reuse=config.tier2_cache_reuse,
                tau_inject=config.tier2_tau_inject,
                tau_wrap_up=config.tier2_tau_wrap_up,
            )
            _SHARED_TIER2[key] = distiller
        return distiller


def close_shared_thalamus_backends() -> None:
    with _SHARED_BACKEND_LOCK:
        for scorer in _SHARED_TIER1.values():
            try:
                scorer.close()
            except Exception:
                pass
        _SHARED_TIER1.clear()
        for distiller in _SHARED_TIER2.values():
            try:
                distiller.close()
            except Exception:
                pass
        _SHARED_TIER2.clear()


atexit.register(close_shared_thalamus_backends)


class NeuralThalamusCoordinator:
    """Coordinates heuristic gate + Tier 1 ONNX + optional Tier 2 GGUF with strict timeouts."""

    def __init__(
        self,
        config: ThalamusConfig,
        tier1: Tier1OnnxScorer | None = None,
        tier2: Tier2GgufDistiller | None = None,
        *,
        owns_backends: bool = True,
    ) -> None:
        self.config = config
        self.owns_backends = bool(owns_backends)
        if tier1 is not None:
            self.tier1: Any = tier1
        elif owns_backends and config.mode in ("shadow", "tier1", "cascade") and config.tier1_bundle_path:
            self.tier1 = Tier1OnnxScorer(
                config.tier1_bundle_path,
                threads=config.tier1_threads,
                tau_inject_override=config.tier1_tau_inject,
                tau_loop_override=config.tier1_tau_loop,
            )
        else:
            self.tier1 = None

        if tier2 is not None:
            self.tier2: Any = tier2
        elif owns_backends and config.mode in ("tier2", "cascade") and (config.tier2_gguf_path or config.tier2_server_url):
            self.tier2 = Tier2GgufDistiller(
                config.tier2_gguf_path,
                threads=config.tier2_threads,
                server_url=config.tier2_server_url,
                llama_server_bin=config.tier2_llama_server_bin,
                ctx_size=config.tier2_ctx_size,
                cache_reuse=config.tier2_cache_reuse,
                tau_inject=config.tier2_tau_inject,
                tau_wrap_up=config.tier2_tau_wrap_up,
            )
        else:
            self.tier2 = None

        self._loop_streak = 0
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="thalamus")

    @classmethod
    def from_config_shared(cls, config: ThalamusConfig) -> "NeuralThalamusCoordinator":
        """Create a per-request coordinator sharing process-wide lazy ONNX/llama-server backends."""
        t1 = get_shared_tier1(config)
        t2 = get_shared_tier2(config)
        return cls(config, tier1=t1, tier2=t2, owns_backends=False)

    def reset_turn(self) -> None:
        self._loop_streak = 0

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        if not self.owns_backends:
            return
        if self.tier1 is not None and hasattr(self.tier1, "close"):
            self.tier1.close()
        if self.tier2 is not None and hasattr(self.tier2, "close"):
            self.tier2.close()

    def _heuristic_passthrough(
        self,
        heuristic_fire: bool,
        heuristic_reason: str,
        heuristic_winner: ThalamusCandidateInput | None,
        *,
        fallback_used: bool = False,
        error: str | None = None,
        elapsed_ms: float = 0.0,
        top_score: ThalamusScore | None = None,
    ) -> ThalamusDecision:
        return ThalamusDecision(
            mode=self.config.mode,
            fire=heuristic_fire,
            reason=heuristic_reason,
            winner=heuristic_winner,
            top_score=top_score,
            loop_streak=self._loop_streak,
            total_latency_ms=elapsed_ms,
            fallback_used=fallback_used,
            error=error,
        )

    def evaluate_sync(
        self,
        *,
        task_goal: str,
        clause: str,
        candidates: list[ThalamusCandidateInput],
        heuristic_fire: bool,
        heuristic_reason: str,
        heuristic_winner: ThalamusCandidateInput | None,
        clause_index: int | None = None,
    ) -> ThalamusDecision:
        t0 = time.perf_counter()
        if self.config.mode == "off" or not candidates:
            return self._heuristic_passthrough(heuristic_fire, heuristic_reason, heuristic_winner)

        eligible = [c for c in candidates if c.normalized_ratio >= self.config.tier1_prefilter_ratio]
        if not eligible:
            return self._heuristic_passthrough(
                heuristic_fire,
                heuristic_reason,
                heuristic_winner,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if self.config.mode == "tier2":
            cand = max(eligible, key=lambda c: c.normalized_ratio)
            if self.tier2 is None:
                return self._heuristic_passthrough(
                    heuristic_fire,
                    heuristic_reason,
                    heuristic_winner,
                    fallback_used=True,
                    error="tier2_not_configured",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            t2_dec, t2_text, _ = self.tier2.distill(task_goal, clause, cand)
            total_ms = (time.perf_counter() - t0) * 1000.0
            if t2_dec == "INJECT" and t2_text:
                return ThalamusDecision(
                    mode=self.config.mode,
                    fire=True,
                    reason="tier2_inject",
                    winner=cand,
                    distilled_whisper=t2_text,
                    tier2_decision=t2_dec,
                    loop_streak=self._loop_streak,
                    total_latency_ms=total_ms,
                )
            if t2_dec == "WRAP_UP" and t2_text:
                self._loop_streak = 0
                return ThalamusDecision(
                    mode=self.config.mode,
                    fire=True,
                    reason="tier2_wrap_up",
                    winner=cand,
                    wrap_up_nudge=t2_text,
                    tier2_decision=t2_dec,
                    loop_streak=0,
                    total_latency_ms=total_ms,
                )
            if t2_dec == "SKIP":
                return ThalamusDecision(
                    mode=self.config.mode,
                    fire=False,
                    reason="tier2_skip",
                    winner=None,
                    tier2_decision=t2_dec,
                    loop_streak=self._loop_streak,
                    total_latency_ms=total_ms,
                )
            return self._heuristic_passthrough(
                heuristic_fire,
                heuristic_reason,
                heuristic_winner,
                fallback_used=True,
                error=f"tier2_{t2_dec.lower()}",
                elapsed_ms=total_ms,
            )

        if self.tier1 is None:
            return self._heuristic_passthrough(
                heuristic_fire,
                heuristic_reason,
                heuristic_winner,
                fallback_used=True,
                error="tier1_not_configured",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        scores = self.tier1.score_candidates(task_goal, clause, eligible, top_k=self.config.tier1_top_k)
        scores.sort(key=lambda s: (1 if s.action_label == 2 else 0, s.p_inject), reverse=True)
        top = scores[0]

        if any(s.loop_flag for s in scores):
            self._loop_streak += 1
        else:
            self._loop_streak = 0

        if self.config.mode == "shadow":
            return self._heuristic_passthrough(
                heuristic_fire,
                heuristic_reason,
                heuristic_winner,
                top_score=top,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        loop_eligible = (clause_index is None) or (clause_index >= self.config.loop_min_clause)
        if top.action_label == 2:
            t1_fire = True
            t1_reason = "tier1_inject"
            t1_winner = top.candidate
        elif loop_eligible and self._loop_streak >= self.config.loop_min_streak and self.config.mode == "cascade":
            t1_fire = False
            t1_reason = "tier1_loop_risk"
            t1_winner = top.candidate
        else:
            t1_fire = False
            t1_reason = f"tier1_skip_{top.action_name.lower()}"
            t1_winner = None

        if self.config.mode == "tier1" or (not t1_fire and t1_reason != "tier1_loop_risk"):
            return ThalamusDecision(
                mode=self.config.mode,
                fire=t1_fire,
                reason=t1_reason,
                winner=t1_winner,
                top_score=top,
                loop_streak=self._loop_streak,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if self.tier2 is None:
            return ThalamusDecision(
                mode=self.config.mode,
                fire=t1_fire,
                reason="tier1_inject_no_t2" if t1_fire else t1_reason,
                winner=t1_winner,
                top_score=top,
                loop_streak=self._loop_streak,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_used=True,
            )

        t2_dec, t2_text, _ = self.tier2.distill(task_goal, clause, top.candidate)
        total_ms = (time.perf_counter() - t0) * 1000.0

        # Never let Tier 2 overwrite a real Tier 1 INJECT_NOW with WRAP_UP.
        if t2_dec == "WRAP_UP" and t1_reason == "tier1_inject":
            ft_meta = getattr(self.tier2, "last_meta", None) or {}
            if (ft_meta.get("first_tok_probs") or {}).get("p_inject", 0.0) >= (self.config.tier2_tau_inject or 0.35):
                t2_dec = "INJECT"
                t2_text = ""
            else:
                t2_dec = "SKIP"
                t2_text = None

        if t2_dec == "INJECT" and t2_text:
            lit_ok = True
            missing_lits: list[str] = []
            if self.config.tier2_literal_fallback:
                lit_ok, missing_lits = check_literal_preservation(top.candidate, t2_text)
            return ThalamusDecision(
                mode=self.config.mode,
                fire=True,
                reason="cascade_inject" if lit_ok else "cascade_inject_literal_fallback",
                winner=top.candidate,
                top_score=top,
                distilled_whisper=(t2_text if lit_ok else None),
                tier2_decision=t2_dec,
                loop_streak=self._loop_streak,
                total_latency_ms=total_ms,
                fallback_used=(not lit_ok),
                extra={
                    "literal_fallback_used": (not lit_ok),
                    "missing_literals": missing_lits,
                    "raw_distilled_whisper": t2_text,
                },
            )
        if t2_dec == "INJECT" and not t2_text and t1_reason == "tier1_inject" and self.config.tier2_literal_fallback:
            return ThalamusDecision(
                mode=self.config.mode,
                fire=True,
                reason="cascade_inject_literal_fallback",
                winner=top.candidate,
                top_score=top,
                distilled_whisper=None,
                tier2_decision=t2_dec,
                loop_streak=self._loop_streak,
                total_latency_ms=total_ms,
                fallback_used=True,
                extra={"literal_fallback_used": True, "missing_literals": ["wrap_up_suppressed"]},
            )
        if t2_dec == "WRAP_UP" and t2_text:
            self._loop_streak = 0
            return ThalamusDecision(
                mode=self.config.mode,
                fire=True,
                reason="cascade_wrap_up",
                winner=top.candidate,
                top_score=top,
                wrap_up_nudge=t2_text,
                tier2_decision=t2_dec,
                loop_streak=0,
                total_latency_ms=total_ms,
            )
        if t2_dec == "SKIP":
            return ThalamusDecision(
                mode=self.config.mode,
                fire=False,
                reason="cascade_t2_skip",
                winner=None,
                top_score=top,
                tier2_decision=t2_dec,
                loop_streak=self._loop_streak,
                total_latency_ms=total_ms,
            )
        return ThalamusDecision(
            mode=self.config.mode,
            fire=t1_fire,
            reason=f"cascade_fallback_{t2_dec.lower()}",
            winner=t1_winner,
            top_score=top,
            tier2_decision=t2_dec,
            loop_streak=self._loop_streak,
            total_latency_ms=total_ms,
            fallback_used=True,
        )

    async def evaluate_async(
        self,
        *,
        task_goal: str,
        clause: str,
        candidates: list[ThalamusCandidateInput],
        heuristic_fire: bool,
        heuristic_reason: str,
        heuristic_winner: ThalamusCandidateInput | None,
        clause_index: int | None = None,
    ) -> ThalamusDecision:
        if self.config.mode == "off":
            return self._heuristic_passthrough(heuristic_fire, heuristic_reason, heuristic_winner)

        if self.config.mode == "tier2":
            budget_ms = self.config.tier2_timeout_ms
        elif self.config.mode == "cascade":
            budget_ms = self.config.tier1_timeout_ms + self.config.tier2_timeout_ms
        else:
            budget_ms = self.config.tier1_timeout_ms
        t0 = time.perf_counter()
        loop = asyncio.get_running_loop()
        try:
            fut = loop.run_in_executor(
                self._executor,
                lambda: self.evaluate_sync(
                    task_goal=task_goal,
                    clause=clause,
                    candidates=candidates,
                    heuristic_fire=heuristic_fire,
                    heuristic_reason=heuristic_reason,
                    heuristic_winner=heuristic_winner,
                    clause_index=clause_index,
                ),
            )
            return await asyncio.wait_for(fut, timeout=budget_ms / 1000.0)
        except asyncio.TimeoutError:
            elapsed = (time.perf_counter() - t0) * 1000.0
            if self.config.fallback_to_heuristic:
                return self._heuristic_passthrough(
                    heuristic_fire,
                    heuristic_reason,
                    heuristic_winner,
                    fallback_used=True,
                    error="timeout",
                    elapsed_ms=elapsed,
                )
            return ThalamusDecision(
                mode=self.config.mode,
                fire=False,
                reason="thalamus_timeout_suppress",
                total_latency_ms=elapsed,
                fallback_used=True,
                error="timeout",
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            if self.config.fallback_to_heuristic:
                return self._heuristic_passthrough(
                    heuristic_fire,
                    heuristic_reason,
                    heuristic_winner,
                    fallback_used=True,
                    error=f"{type(exc).__name__}: {exc}",
                    elapsed_ms=elapsed,
                )
            return ThalamusDecision(
                mode=self.config.mode,
                fire=False,
                reason="thalamus_error_suppress",
                total_latency_ms=elapsed,
                fallback_used=True,
                error=f"{type(exc).__name__}: {exc}",
            )

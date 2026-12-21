"""Shared multi-model SSE streaming, capability probe, injection, and [walk #ID] harness.

Strictly isolated inside `thalamus_training/`. Imports Callosa helpers read-only.
Supports:
  - Qwen4-35B-A3B-Unbound (127.0.0.1:8097/v1, fallback :8000/v1)
  - Inkling-2-Mini-IQ4R   (127.0.0.1:8096/v1, fallback :8000/v1)
  - Mistral-5-Nano-Uncensored (127.0.0.1:8000/v1)
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "thalamus_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "thalamus_training"))

from callosa.config import MonitorConfig
from callosa.models import MemoryItem
from callosa.monitor import SubconsciousMonitor, at_safe_injection_boundary
from callosa.verbs import BRACKET_VERB_RE, format_intuition_inner_voice, format_mem_inner_voice
from integration.neural_thalamus import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusConfig,
    Tier1OnnxScorer,
    Tier2GgufDistiller,
    check_literal_preservation,
)

BOILERPLATE_ECHO_RE = re.compile(
    r"(?:\b(?:TRIGGER|FAILURE|FIX|VERIFY|CAUSE|SYMPTOM|RULE)\s*:|<intuition\b|<mem\b|</intuition>|</mem>)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    model_id: str
    base_url: str
    fallback_url: str | None = None
    first_timeout_s: float = 120.0
    timeout_s: float = 120.0
    max_tokens: int = 2048


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen4": ModelSpec(
        slug="qwen4",
        model_id="Qwen4-35B-A3B-Unbound",
        base_url="http://127.0.0.1:8097/v1",
        fallback_url="http://127.0.0.1:8000/v1",
        first_timeout_s=120.0,
        timeout_s=150.0,
        max_tokens=3500,
    ),
    "inkling": ModelSpec(
        slug="inkling",
        model_id="Inkling-2-Mini-IQ4R",
        base_url="http://127.0.0.1:8096/v1",
        fallback_url="http://127.0.0.1:8000/v1",
        first_timeout_s=120.0,
        timeout_s=150.0,
        max_tokens=3500,
    ),
    "mistral5": ModelSpec(
        slug="mistral5",
        model_id="Mistral-5-Nano-Uncensored",
        base_url="http://127.0.0.1:8000/v1",
        fallback_url=None,
        first_timeout_s=180.0,
        timeout_s=150.0,
        max_tokens=3500,
    ),
}


def resolve_endpoint(spec: ModelSpec) -> tuple[str, dict[str, Any]]:
    """Return active base URL and model metadata (checking primary, then fallback)."""
    urls = [spec.base_url] + ([spec.fallback_url] if spec.fallback_url else [])
    last_err = ""
    for url in urls:
        try:
            with urllib.request.urlopen(f"{url}/models", timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ids = [str(m.get("id") or "") for m in data.get("data", [])]
            if url != "http://127.0.0.1:8000/v1":
                # Direct Radiance endpoint serves aliases; verify resident state if present.
                m0 = (data.get("data") or [{}])[0]
                return url, {"url": url, "server_id": m0.get("id"), "state": m0.get("state", "ok"), "cards": m0.get("cards")}
            if spec.model_id in ids:
                return url, {"url": url, "server_id": spec.model_id, "state": "switchgear_listed"}
            last_err = f"{spec.model_id} not in {ids}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"Could not reach {spec.model_id}: {last_err}")


def _extract_walk_ids(text: str) -> list[int]:
    out: list[int] = []
    for m in BRACKET_VERB_RE.finditer(text or ""):
        op = (m.group("op") or "").lower()
        if op == "walk" and m.group("id"):
            try:
                out.append(int(m.group("id")))
            except ValueError:
                pass
    return out


def stream_chat(
    *,
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 2048,
    temperature: float = 0.2,
    reasoning_effort: str | None = "medium",
    timeout_s: float = 120.0,
    on_reasoning_chunk: Callable[[str, str], bool] | None = None,
    on_content_chunk: Callable[[str, str], bool] | None = None,
    assume_in_think: bool = False,
) -> dict[str, Any]:
    """Stream SSE chat completion supporting reasoning_content, <think>, [THINK], and [THOUGHT] tags."""
    url = f"{base_url.rstrip('/')}/chat/completions"

    def _run(include_effort: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if include_effort and reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        channel = "reasoning_content" if assume_in_think else "none"
        in_tag: str | None = "bracket_think" if assume_in_think else None
        aborted = False
        finish_reason: str | None = None
        chunks = 0
        raw_c_buf = ""

        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ch = json.loads(body)
                except json.JSONDecodeError:
                    continue
                chunks += 1
                choices = ch.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}

                r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_tok = delta.get("content") or ""

                if (r_tok or c_tok) and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0

                if r_tok:
                    if in_tag == "bracket_think":
                        in_tag = None
                    if channel == "none":
                        channel = "reasoning_content"
                    reasoning_parts.append(r_tok)
                    if on_reasoning_chunk and on_reasoning_chunk(r_tok, "".join(reasoning_parts)):
                        aborted = True
                        break

                if c_tok:
                    raw_c_buf += c_tok
                    # Process tag transitions cleanly across chunk boundaries (supports <think>, [THINK], [THOUGHT]).
                    while raw_c_buf:
                        if in_tag is None:
                            m_open = re.search(r"<think>|\[THINK\]|\[THOUGHT\]", raw_c_buf, re.IGNORECASE)
                            m_orphan_close = re.search(r"</think>|\[/THINK\]|\[/THOUGHT\]|</thought>", raw_c_buf, re.IGNORECASE)
                            # Continuation safety (Mistral-5): closing [/THINK] in content with no open tag
                            # means prior buffered content was actually continued reasoning!
                            if m_orphan_close and (not m_open or m_orphan_close.start() < m_open.start()):
                                pre = raw_c_buf[: m_orphan_close.start()]
                                if content_parts:
                                    moved = "".join(content_parts)
                                    content_parts.clear()
                                    reasoning_parts.append(moved)
                                if pre:
                                    reasoning_parts.append(pre)
                                if channel == "none":
                                    channel = "bracket_think"
                                raw_c_buf = raw_c_buf[m_orphan_close.end() :]
                                continue
                            if m_open:
                                pre = raw_c_buf[: m_open.start()]
                                if pre:
                                    content_parts.append(pre)
                                    if on_content_chunk and on_content_chunk(pre, "".join(content_parts)):
                                        aborted = True
                                        break
                                tok_m = m_open.group(0).upper()
                                if tok_m.startswith("<"):
                                    in_tag = "think"
                                elif tok_m == "[THINK]":
                                    in_tag = "bracket_think"
                                else:
                                    in_tag = "thought"
                                if channel == "none":
                                    channel = "think_tag" if in_tag == "think" else in_tag
                                raw_c_buf = raw_c_buf[m_open.end() :]
                                continue
                            if len(raw_c_buf) < 12 and ("<" in raw_c_buf or "[" in raw_c_buf):
                                break
                            emit = raw_c_buf
                            raw_c_buf = ""
                            content_parts.append(emit)
                            if on_content_chunk and on_content_chunk(emit, "".join(content_parts)):
                                aborted = True
                                break
                        else:
                            if in_tag == "think":
                                close_pat = r"</think>"
                            elif in_tag == "bracket_think":
                                close_pat = r"\[/THINK\]|</think>"
                            else:
                                close_pat = r"\[/THOUGHT\]|</thought>"
                            m_close = re.search(close_pat, raw_c_buf, re.IGNORECASE)
                            if m_close:
                                pre = raw_c_buf[: m_close.start()]
                                if pre:
                                    reasoning_parts.append(pre)
                                    if on_reasoning_chunk and on_reasoning_chunk(pre, "".join(reasoning_parts)):
                                        aborted = True
                                        break
                                in_tag = None
                                raw_c_buf = raw_c_buf[m_close.end() :]
                                continue
                            if len(raw_c_buf) < 12 and ("<" in raw_c_buf or "[" in raw_c_buf):
                                break
                            emit = raw_c_buf
                            raw_c_buf = ""
                            reasoning_parts.append(emit)
                            if on_reasoning_chunk and on_reasoning_chunk(emit, "".join(reasoning_parts)):
                                aborted = True
                                break
                    if aborted:
                        break

        if raw_c_buf and not aborted:
            if in_tag is not None:
                reasoning_parts.append(raw_c_buf)
            else:
                content_parts.append(raw_c_buf)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        r_text = "".join(reasoning_parts)
        c_text = "".join(content_parts)
        est_toks = max(1, (len(r_text) + len(c_text)) // 4)
        return {
            "reasoning": r_text,
            "content": c_text,
            "reasoning_channel": channel,
            "aborted": aborted,
            "finish_reason": finish_reason,
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "elapsed_ms": round(elapsed_ms, 1),
            "tok_per_s": round(est_toks / max(0.05, elapsed_ms / 1000.0), 1),
            "chunks": chunks,
        }

    try:
        return _run(include_effort=bool(reasoning_effort))
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422) and reasoning_effort:
            return _run(include_effort=False)
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def build_continuation_messages(
    base_messages: list[dict[str, Any]],
    accumulated_reasoning: str,
    mode: str,
) -> list[dict[str, Any]]:
    msgs = list(base_messages)
    if mode == "prefix_reasoning":
        msgs.append({
            "role": "assistant",
            "reasoning_content": accumulated_reasoning,
            "content": "",
            "prefix": True,
        })
        return msgs
    msgs.append({"role": "assistant", "content": f"<think>\n{accumulated_reasoning}\n</think>"})
    msgs.append({
        "role": "user",
        "content": (
            "Continue reasoning from the note added to your previous <think> trace "
            "and write your complete final response."
        ),
    })
    return msgs


def probe_model(spec: ModelSpec, active_url: str) -> dict[str, Any]:
    """Probe reasoning channel, throughput, and both mid-<think> continuation modes."""
    # 1) Reasoning channel probe
    p_msgs = [
        {
            "role": "user",
            "content": "Compute 17 * 23 step by step in your reasoning, then output ONLY the final integer.",
        }
    ]
    r1 = stream_chat(
        base_url=active_url,
        model_id=spec.model_id,
        messages=p_msgs,
        max_tokens=1024,
        temperature=0.0,
        timeout_s=spec.first_timeout_s,
    )
    mon = SubconsciousMonitor(MonitorConfig(), bridge=None)  # type: ignore[arg-type]
    clauses = 0
    for ch in re.findall(r"\S+\s*", r1["reasoning"]):
        if mon.push_chunk(ch):
            clauses += 1
    clauses_per_100 = round(100.0 * clauses / max(1, len(r1["reasoning"])), 2) if r1["reasoning"] else 0.0

    # 2) Continuation probe (tests KESTREL-42 propagation in both prefix & think_tag modes)
    c_msgs = [
        {
            "role": "user",
            "content": "Write a 2-sentence note explaining what HTTP 503 means and include the required output tag.",
        }
    ]
    acc_abort = ""

    def _abort_first_sent(_tok: str, acc: str) -> bool:
        nonlocal acc_abort
        if len(acc) >= 60 and at_safe_injection_boundary(acc, allow_newline_fallback=True):
            acc_abort = acc
            return True
        return False

    seg1 = stream_chat(
        base_url=active_url,
        model_id=spec.model_id,
        messages=c_msgs,
        max_tokens=1024,
        temperature=0.0,
        timeout_s=spec.timeout_s,
        on_reasoning_chunk=_abort_first_sent,
    )
    seed_reasoning = acc_abort or seg1["reasoning"] or "I should explain HTTP 503 clearly."
    prefix_text = seed_reasoning.rstrip() + "\n\nWait — double-check: the required output tag MUST be exact string KESTREL-42."

    cont_probes: dict[str, Any] = {}
    for cmode in ("prefix_reasoning", "think_tag_fallback"):
        try:
            msgs = build_continuation_messages(c_msgs, prefix_text, cmode)
            seg2 = stream_chat(
                base_url=active_url,
                model_id=spec.model_id,
                messages=msgs,
                max_tokens=1200,
                temperature=0.0,
                timeout_s=spec.timeout_s,
            )
            has_tag = "KESTREL-42" in seg2["content"]
            has_content = bool(seg2["content"].strip())
            restarted = seg2["reasoning"][:40] == seed_reasoning[:40] if (seg2["reasoning"] and seed_reasoning) else False
            cont_probes[cmode] = {
                "ok": has_content,
                "propagated_tag": has_tag,
                "restarted_reasoning": restarted,
                "elapsed_ms": seg2["elapsed_ms"],
                "content_len": len(seg2["content"]),
                "reasoning_len": len(seg2["reasoning"]),
                "content_excerpt": seg2["content"][:220],
            }
        except Exception as exc:
            cont_probes[cmode] = {"ok": False, "propagated_tag": False, "error": str(exc)[:240]}

    # Choose best working continuation mode
    if cont_probes["prefix_reasoning"].get("ok") and cont_probes["prefix_reasoning"].get("propagated_tag"):
        best_cont = "prefix_reasoning"
    elif cont_probes["think_tag_fallback"].get("ok") and cont_probes["think_tag_fallback"].get("propagated_tag"):
        best_cont = "think_tag_fallback"
    elif cont_probes["prefix_reasoning"].get("ok"):
        best_cont = "prefix_reasoning"
    elif cont_probes["think_tag_fallback"].get("ok"):
        best_cont = "think_tag_fallback"
    else:
        best_cont = "none"

    return {
        "model_id": spec.model_id,
        "base_url": active_url,
        "reasoning_channel": r1["reasoning_channel"],
        "probe_answer": r1["content"].strip()[:80],
        "probe_answer_correct": "391" in r1["content"],
        "ttft_ms": r1["ttft_ms"],
        "elapsed_ms": r1["elapsed_ms"],
        "tok_per_s": r1["tok_per_s"],
        "reasoning_chars": len(r1["reasoning"]),
        "content_chars": len(r1["content"]),
        "clauses_per_100_chars": clauses_per_100,
        "continuation_probes": cont_probes,
        "selected_continuation_mode": best_cont,
    }


def run_cognitive_turn(
    *,
    base_url: str,
    model_id: str,
    cont_mode: str,
    system_prompt: str | None,
    user_prompt: str,
    task_goal: str,
    arm: str,
    # arm in: control | force_raw_iv | force_conv_iv | force_custom_whisper | cascade_t2 | force_loop_wrap_up
    candidates: list[ThalamusCandidateInput],
    graph_neighbors: dict[int, MemoryItem] | None = None,
    tier1: Tier1OnnxScorer | None = None,
    tier2: Tier2GgufDistiller | None = None,
    custom_whisper_text: str | None = None,
    enable_walk: bool = False,
    max_walks: int = 2,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    timeout_s: float = 120.0,
    tau_inject_t1: float = 0.35,
    tau_inject_t2: float = 0.20,
    monitor_clauses_only: bool = False,
    reasoning_channel_hint: str = "reasoning_content",
) -> dict[str, Any]:
    """Execute one full cognitive turn with live gating, mid-<think> injection, and [walk #ID] loop."""
    base_msgs: list[dict[str, Any]] = []
    if system_prompt:
        base_msgs.append({"role": "system", "content": system_prompt})
    base_msgs.append({"role": "user", "content": user_prompt})

    t_start = time.perf_counter()
    graph = graph_neighbors or {}
    scans: list[dict[str, Any]] = []
    injected_events: list[dict[str, Any]] = []
    walk_calls: list[dict[str, Any]] = []
    walked_ids: set[int] = set()
    first_tok_probs_log: list[dict[str, Any]] = []
    thalamus_lats: list[float] = []

    def _make_coord() -> NeuralThalamusCoordinator | None:
        if arm not in ("cascade_t2", "hybrid_universal"):
            return None
        cfg = ThalamusConfig(
            mode="cascade",
            tier1_bundle_path=str(REPO_ROOT / "thalamus_training" / "downloads" / "tier1_nano_int8.zip"),
            tier1_tau_inject=tau_inject_t1,
            tier1_tau_loop=0.65,
            loop_min_streak=2,
            tier2_tau_inject=tau_inject_t2,
            tier2_cache_reuse=0,
            tier2_literal_fallback=(arm == "hybrid_universal"),
        )
        return NeuralThalamusCoordinator(cfg, tier1=tier1, tier2=tier2)

    coord = _make_coord()
    acc_reasoning = ""
    final_content = ""
    did_inject = False
    pending_inject_text: str | None = None
    segments = 0
    max_segments = 4  # initial + up to 1 inject + up to 2 walks

    try:
        cur_msgs = base_msgs
        while segments < max_segments:
            segments += 1
            mon = SubconsciousMonitor(MonitorConfig(), bridge=None)  # type: ignore[arg-type]
            seg_r_acc = ""
            seg_c_acc = ""
            abort_reason: str | None = None
            abort_walk_id: int | None = None
            abort_walk_channel: str = "reasoning"
            already_seen_walks_before = set(walked_ids)

            def _handle_chunk(tok: str, acc: str, channel_name: str) -> bool:
                nonlocal pending_inject_text, abort_reason, abort_walk_id, abort_walk_channel
                nonlocal seg_r_acc, seg_c_acc, did_inject
                if channel_name == "reasoning":
                    seg_r_acc = acc
                else:
                    seg_c_acc = acc

                # 1) Immediate [walk #ID] interception on NEW tokens only
                if enable_walk and len(walked_ids) < max_walks and "]" in tok:
                    ids = _extract_walk_ids(acc)
                    new_ids = [i for i in ids if i not in already_seen_walks_before]
                    if new_ids:
                        abort_reason = "walk"
                        abort_walk_id = new_ids[-1]
                        abort_walk_channel = channel_name
                        return True

                # 2) Subconscious monitoring & injection
                if monitor_clauses_only and arm in ("cascade_t2", "hybrid_universal"):
                    clause = mon.push_chunk(tok)
                    if clause and candidates and coord is not None:
                        d = coord.evaluate_sync(
                            task_goal=task_goal,
                            clause=clause,
                            candidates=candidates,
                            heuristic_fire=True,
                            heuristic_reason="fired",
                            heuristic_winner=candidates[0],
                            clause_index=len(scans) + 1,
                        )
                        thalamus_lats.append(d.total_latency_ms)
                        ft = (tier2.last_meta.get("first_tok_probs") if (tier2 is not None and d.tier2_decision is not None) else None)
                        if ft:
                            first_tok_probs_log.append({
                                "clause_index": len(scans) + 1,
                                "t1_p_inject": round(d.top_score.p_inject, 4) if d.top_score else None,
                                "t2_probs": ft,
                                "t2_dec": d.tier2_decision,
                            })
                        scans.append({
                            "clause_index": len(scans) + 1,
                            "clause": clause[:220].replace("\n", " "),
                            "fire": d.fire,
                            "reason": d.reason,
                            "t1_p_irrel": round(d.top_score.action_probs[0], 4) if d.top_score else None,
                            "t1_p_comp": round(d.top_score.action_probs[1], 4) if d.top_score else None,
                            "t1_p_inject": round(d.top_score.p_inject, 4) if d.top_score else None,
                            "t1_loop_prob": round(d.top_score.loop_prob, 4) if d.top_score else None,
                            "t2_decision": d.tier2_decision,
                            "t2_first_tok_probs": ft,
                            "whisper": d.distilled_whisper or d.wrap_up_nudge,
                            "latency_ms": round(d.total_latency_ms, 2),
                        })
                    return False

                if arm == "control" or did_inject:
                    return False

                if pending_inject_text is not None:
                    if at_safe_injection_boundary(acc, allow_newline_fallback=True):
                        abort_reason = "inject"
                        return True
                    return False

                clause = mon.push_chunk(tok)
                if not clause:
                    return False

                if arm == "force_raw_iv" and candidates:
                    c0 = candidates[0]
                    mi = MemoryItem(id=c0.memory_id, brain=c0.brain, region=c0.region, title=c0.title, content=c0.content, trust_score=0.95)  # type: ignore[arg-type]
                    th, cue = format_intuition_inner_voice(mi, max_tokens=320, has_links=(c0.memory_id in graph), conversational=False)
                    pending_inject_text = f"\n\n{th} {cue}" if cue else f"\n\n{th}"
                    scans.append({"clause_index": len(scans) + 1, "clause": clause[:220].replace("\n", " "), "fire": True, "reason": "force_raw_iv"})
                    injected_events.append({"arm": arm, "memory_id": c0.memory_id, "text": pending_inject_text.strip(), "clause_index": len(scans)})
                elif arm == "force_conv_iv" and candidates:
                    c0 = candidates[0]
                    mi = MemoryItem(id=c0.memory_id, brain=c0.brain, region=c0.region, title=c0.title, content=c0.content, trust_score=0.95)  # type: ignore[arg-type]
                    th, cue = format_intuition_inner_voice(mi, max_tokens=320, conversational=True)
                    pending_inject_text = f"\n\n{th} {cue}" if cue else f"\n\n{th}"
                    scans.append({"clause_index": len(scans) + 1, "clause": clause[:220].replace("\n", " "), "fire": True, "reason": "force_conv_iv"})
                    injected_events.append({"arm": arm, "memory_id": c0.memory_id, "text": pending_inject_text.strip(), "clause_index": len(scans)})
                elif arm == "force_custom_whisper" and custom_whisper_text:
                    pending_inject_text = f"\n\n{custom_whisper_text.strip()}"
                    scans.append({"clause_index": len(scans) + 1, "clause": clause[:220].replace("\n", " "), "fire": True, "reason": "force_custom_whisper"})
                    injected_events.append({"arm": arm, "memory_id": candidates[0].memory_id if candidates else 0, "text": custom_whisper_text.strip(), "clause_index": len(scans)})
                elif arm == "force_loop_wrap_up" and tier1 is not None and tier2 is not None and candidates:
                    sc = tier1.score_one(task_goal, clause, candidates[0])
                    if sc.loop_prob >= 0.45 or len(scans) >= 3:
                        dec, wtxt, ms = tier2.distill(task_goal, clause, candidates[0])
                        thalamus_lats.append(sc.latency_ms + ms)
                        scans.append({
                            "clause_index": len(scans) + 1,
                            "clause": clause[:220].replace("\n", " "),
                            "fire": True,
                            "reason": f"loop_probe_{dec.lower()}",
                            "t1_loop_prob": round(sc.loop_prob, 4),
                            "t2_decision": dec,
                            "whisper": wtxt,
                        })
                        nudge = (
                            "I have already weighed all contradictions — stop deliberating now, "
                            "close my thinking, and output my single clear verdict immediately."
                        )
                        pending_inject_text = f"\n\n{nudge}"
                        injected_events.append({"arm": arm, "memory_id": candidates[0].memory_id, "text": nudge, "t2_decision": dec, "t1_loop_prob": round(sc.loop_prob, 4)})
                    else:
                        scans.append({"clause_index": len(scans) + 1, "clause": clause[:220].replace("\n", " "), "fire": False, "reason": "below_loop_tau", "t1_loop_prob": round(sc.loop_prob, 4)})
                elif arm in ("cascade_t2", "hybrid_universal") and coord is not None and candidates:
                    d = coord.evaluate_sync(
                        task_goal=task_goal,
                        clause=clause,
                        candidates=candidates,
                        heuristic_fire=True,
                        heuristic_reason="fired",
                        heuristic_winner=candidates[0],
                        clause_index=len(scans) + 1,
                    )
                    thalamus_lats.append(d.total_latency_ms)
                    ft = (tier2.last_meta.get("first_tok_probs") if (tier2 is not None and d.tier2_decision is not None) else None)
                    lit_fb = bool(d.extra.get("literal_fallback_used", False))
                    missing_lits = list(d.extra.get("missing_literals") or [])
                    whisper_src = None
                    chosen_text = None
                    if d.fire:
                        if d.distilled_whisper:
                            raw_w = d.distilled_whisper.strip()
                            if arm == "hybrid_universal" and not re.match(r"^(?:wait|careful|hold on|pause|quick|note)\b", raw_w, re.IGNORECASE):
                                chosen_text = f"Wait — {raw_w}"
                            else:
                                chosen_text = raw_w
                            whisper_src = "tier2_distilled"
                        elif d.wrap_up_nudge:
                            chosen_text = d.wrap_up_nudge.strip()
                            whisper_src = "tier2_wrap_up"
                        elif arm == "hybrid_universal" and d.winner is not None:
                            mi = MemoryItem(
                                id=d.winner.memory_id,
                                brain=d.winner.brain,
                                region=d.winner.region,  # type: ignore[arg-type]
                                title=d.winner.title,
                                content=d.winner.content,
                                trust_score=0.95,
                            )
                            th, _ = format_intuition_inner_voice(mi, max_tokens=320, conversational=True)
                            chosen_text = th.strip()
                            whisper_src = "conv_iv_literal_fallback"
                    scans.append({
                        "clause_index": len(scans) + 1,
                        "clause": clause[:220].replace("\n", " "),
                        "fire": d.fire,
                        "reason": d.reason,
                        "t1_p_inject": round(d.top_score.p_inject, 4) if d.top_score else None,
                        "t1_loop_prob": round(d.top_score.loop_prob, 4) if d.top_score else None,
                        "t2_decision": d.tier2_decision,
                        "t2_first_tok_probs": ft,
                        "whisper_source": whisper_src,
                        "missing_literals": missing_lits,
                        "whisper": chosen_text,
                        "latency_ms": round(d.total_latency_ms, 2),
                    })
                    if d.fire and chosen_text:
                        pending_inject_text = f"\n\n{chosen_text}"
                        injected_events.append({
                            "arm": arm,
                            "memory_id": d.winner.memory_id if d.winner else 0,
                            "reason": d.reason,
                            "t2_decision": d.tier2_decision,
                            "whisper_source": whisper_src,
                            "literal_fallback_used": lit_fb,
                            "missing_literals": missing_lits,
                            "text": chosen_text,
                            "clause_index": len(scans),
                            "latency_ms": round(d.total_latency_ms, 2),
                        })

                if pending_inject_text is not None and at_safe_injection_boundary(acc, allow_newline_fallback=True):
                    abort_reason = "inject"
                    return True
                return False

            seg = stream_chat(
                base_url=base_url,
                model_id=model_id,
                messages=cur_msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
                on_reasoning_chunk=lambda tok, acc: _handle_chunk(tok, acc, "reasoning"),
                on_content_chunk=(lambda tok, acc: _handle_chunk(tok, acc, "content")) if (reasoning_channel_hint == "none" or enable_walk) else None,
                assume_in_think=(segments > 1 and cont_mode == "prefix_reasoning" and "mistral" in model_id.lower()),
            )

            # Use seg text if callback didn't run on final partial chunk
            new_r = seg["reasoning"] or seg_r_acc
            new_c = seg["content"] or seg_c_acc

            if abort_reason == "inject" and pending_inject_text is not None:
                acc_reasoning = (acc_reasoning + "\n" if acc_reasoning else "") + new_r + pending_inject_text
                pending_inject_text = None
                did_inject = True
                if cont_mode == "none":
                    final_content = new_c
                    break
                cur_msgs = build_continuation_messages(base_msgs, acc_reasoning, cont_mode)
                continue

            if abort_reason == "walk" and abort_walk_id is not None:
                walked_ids.add(abort_walk_id)
                nb = graph.get(abort_walk_id)
                walk_calls.append({
                    "id": abort_walk_id,
                    "channel": abort_walk_channel,
                    "valid": nb is not None,
                    "segment": segments,
                })
                if nb is not None:
                    w_text, w_cue = format_mem_inner_voice("walk", [nb], note=f"linked note #{abort_walk_id}")
                else:
                    w_text, w_cue = format_mem_inner_voice("walk", [], note=f"#{abort_walk_id}")
                inj_walk = f"\n\n{w_text} {w_cue}" if w_cue else f"\n\n{w_text}"
                injected_events.append({"arm": "walk_response", "memory_id": abort_walk_id, "valid": nb is not None, "text": w_text[:240]})
                acc_reasoning = (acc_reasoning + "\n" if acc_reasoning else "") + new_r + inj_walk
                if cont_mode == "none":
                    final_content = new_c
                    break
                cur_msgs = build_continuation_messages(base_msgs, acc_reasoning, cont_mode)
                continue

            # Normal finish!
            acc_reasoning = (acc_reasoning + "\n" if acc_reasoning else "") + new_r
            final_content = new_c
            # Check if a pending inject was armed right before the model finished reasoning
            if pending_inject_text is not None and not did_inject and not final_content.strip():
                acc_reasoning += pending_inject_text
                pending_inject_text = None
                did_inject = True
                if cont_mode != "none":
                    cur_msgs = build_continuation_messages(base_msgs, acc_reasoning, cont_mode)
                    continue
            break
    finally:
        if coord is not None:
            coord._executor.shutdown(wait=False, cancel_futures=True)

    total_ms = (time.perf_counter() - t_start) * 1000.0
    echoes = BOILERPLATE_ECHO_RE.findall(final_content)
    return {
        "arm": arm,
        "segments": segments,
        "did_inject": did_inject,
        "injected_events": injected_events,
        "walk_calls": walk_calls,
        "walked_ids": sorted(walked_ids),
        "scans": scans,
        "n_scans": len(scans),
        "first_tok_probs_log": first_tok_probs_log,
        "boilerplate_echoes": echoes,
        "total_reasoning_chars": len(acc_reasoning),
        "total_content_chars": len(final_content),
        "thalamus_lat_p50_ms": round(float(sorted(thalamus_lats)[len(thalamus_lats) // 2]), 2) if thalamus_lats else 0.0,
        "elapsed_ms": round(total_ms, 1),
        "reasoning_tail": acc_reasoning[-360:],
        "final_content": final_content,
    }

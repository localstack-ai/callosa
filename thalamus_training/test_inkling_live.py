"""Live streaming end-to-end test of Tier 1 Neural Thalamus against Inkling-2-Mini-IQ4R.

Strictly targets ONLY `http://127.0.0.1:8096/v1` (Inkling-2-Mini-IQ4R, single card).
NEVER touches `:8097` (live Qwen4 benchmark) or `:8000` (local router).
Reads Locira memories strictly read-only (`?mode=ro`) from `bench_results/`.
Saves full structured report to `thalamus_training/downloads/eval_inkling_live.json`.
"""
from __future__ import annotations

import json
import pathlib
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "thalamus_training"))

from callosa.config import MonitorConfig
from callosa.models import MemoryItem
from callosa.monitor import SubconsciousMonitor, at_safe_injection_boundary
from callosa.verbs import format_intuition_inner_voice
from integration.neural_thalamus import (
    NeuralThalamusCoordinator,
    ThalamusCandidateInput,
    ThalamusConfig,
    Tier1OnnxScorer,
)

BASE_URL = "http://127.0.0.1:8096/v1"
MODEL_ID = "Inkling-2-Mini-IQ4R"
PERM_DB = REPO_ROOT / "bench_results" / "inkling_injection_test" / "run3_callosa_locira" / "locira_home" / "permanent" / "brain.db"
BUNDLE_PATH = REPO_ROOT / "thalamus_training" / "downloads" / "tier1_nano_int8.zip"
OUT_JSON = REPO_ROOT / "thalamus_training" / "downloads" / "eval_inkling_live.json"

_BOILERPLATE_ECHO_RE = re.compile(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:|#(?:1290|1359|13114|13116|4|164|271|416)\b", re.IGNORECASE)


def _assert_safe_url(url: str) -> None:
    if not url.startswith("http://127.0.0.1:8096/"):
        raise RuntimeError(f"Refusing non-8096 URL: {url}")


def preflight_check() -> dict[str, Any]:
    url = f"{BASE_URL}/models"
    _assert_safe_url(url)
    with urllib.request.urlopen(url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    for m in data.get("data", []):
        if m.get("id") == MODEL_ID:
            if m.get("state") != "resident":
                raise RuntimeError(f"{MODEL_ID} state is {m.get('state')!r}, not resident")
            return {"id": m["id"], "state": m["state"], "cards": m.get("cards"), "max_model_len": m.get("max_model_len")}
    raise RuntimeError(f"{MODEL_ID} not found on {url}")


def load_memories_ro(ids: list[int]) -> dict[int, ThalamusCandidateInput]:
    uri = f"file:{PERM_DB.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5.0)
    out: dict[int, ThalamusCandidateInput] = {}
    try:
        q = ",".join("?" for _ in ids)
        for row in con.execute(
            f"SELECT id, brain_region, title, content, trust_score FROM items WHERE id IN ({q})",
            ids,
        ):
            mid = int(row[0])
            out[mid] = ThalamusCandidateInput(
                memory_id=mid,
                brain="permanent",
                region=str(row[1] or "neocortex").lower(),
                title=str(row[2] or ""),
                content=str(row[3] or ""),
                normalized_ratio=1.20,  # Simulated heuristic fire level to test Tier 1 gating
                raw_ref={"trust_score": float(row[4] if row[4] is not None else 0.90)},
            )
    finally:
        con.close()
    missing = [i for i in ids if i not in out]
    if missing:
        raise RuntimeError(f"Missing memory IDs in permanent DB: {missing}")
    return out


def stream_inkling(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 900,
    temperature: float = 0.2,
    reasoning_effort: str | None = "medium",
    on_reasoning_chunk: Any = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Stream chat completion from Inkling-2-Mini-IQ4R; supports early abort via on_reasoning_chunk returning True."""
    url = f"{BASE_URL}/chat/completions"
    _assert_safe_url(url)

    def _do_request(include_effort: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": MODEL_ID,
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
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        in_think = False
        aborted = False
        finish_reason = None
        raw_chunk_count = 0

        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                raw_chunk_count += 1
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}

                r_tok = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_tok = delta.get("content") or ""

                if r_tok:
                    reasoning_parts.append(r_tok)
                    if on_reasoning_chunk and on_reasoning_chunk(r_tok, "".join(reasoning_parts)):
                        aborted = True
                        break

                if c_tok:
                    # Handle inline <think>...</think> if emitted in content
                    if "<think>" in c_tok:
                        in_think = True
                        pre, post = c_tok.split("<think>", 1)
                        if pre:
                            content_parts.append(pre)
                        c_tok = post
                    if in_think:
                        if "</think>" in c_tok:
                            pre, post = c_tok.split("</think>", 1)
                            if pre:
                                reasoning_parts.append(pre)
                                if on_reasoning_chunk and on_reasoning_chunk(pre, "".join(reasoning_parts)):
                                    aborted = True
                                    break
                            in_think = False
                            if post:
                                content_parts.append(post)
                        else:
                            reasoning_parts.append(c_tok)
                            if on_reasoning_chunk and on_reasoning_chunk(c_tok, "".join(reasoning_parts)):
                                aborted = True
                                break
                    else:
                        content_parts.append(c_tok)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "reasoning": "".join(reasoning_parts),
            "content": "".join(content_parts),
            "aborted": aborted,
            "finish_reason": finish_reason,
            "elapsed_ms": round(elapsed_ms, 1),
            "chunks": raw_chunk_count,
        }

    try:
        return _do_request(include_effort=bool(reasoning_effort))
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422) and reasoning_effort:
            return _do_request(include_effort=False)
        raise


def make_coordinator(tau_inject: float = 0.35) -> tuple[NeuralThalamusCoordinator, Tier1OnnxScorer]:
    cfg = ThalamusConfig(
        mode="tier1",
        tier1_bundle_path=str(BUNDLE_PATH),
        tier1_threads=4,
        tier1_tau_inject=tau_inject,
        tier1_tau_loop=0.65,
        loop_min_streak=2,
        tier1_top_k=4,
    )
    scorer = Tier1OnnxScorer(BUNDLE_PATH, threads=4, tau_inject_override=tau_inject, tau_loop_override=0.65)
    scorer.load()
    coord = NeuralThalamusCoordinator(cfg, tier1=scorer)
    return coord, scorer


def run_monitored_scenario(
    *,
    name: str,
    task_goal: str,
    user_prompt: str,
    candidates: list[ThalamusCandidateInput],
    max_tokens: int = 800,
    temperature: float = 0.2,
    tau_inject: float = 0.35,
) -> dict[str, Any]:
    coord, scorer = make_coordinator(tau_inject=tau_inject)
    mon = SubconsciousMonitor(MonitorConfig(), bridge=None)  # type: ignore[arg-type]
    scans: list[dict[str, Any]] = []

    def on_chunk(tok: str, _acc: str) -> bool:
        clause = mon.push_chunk(tok)
        if not clause:
            return False
        dec = coord.evaluate_sync(
            task_goal=task_goal,
            clause=clause,
            candidates=candidates,
            heuristic_fire=True,
            heuristic_reason="fired",
            heuristic_winner=candidates[0] if candidates else None,
        )
        sc = dec.top_score
        scans.append({
            "clause_index": len(scans) + 1,
            "clause": clause[:260].replace("\n", " "),
            "fire": dec.fire,
            "reason": dec.reason,
            "latency_ms": round(dec.total_latency_ms, 2),
            "top_id": sc.candidate.memory_id if sc else None,
            "top_title": sc.candidate.title[:90] if sc else None,
            "p_irrel": round(sc.action_probs[0], 4) if sc else None,
            "p_compliant": round(sc.action_probs[1], 4) if sc else None,
            "p_inject": round(sc.action_probs[2], 4) if sc else None,
            "loop_prob": round(sc.loop_prob, 4) if sc else None,
            "loop_streak": dec.loop_streak,
        })
        return False

    res = stream_inkling(
        [{"role": "user", "content": user_prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        on_reasoning_chunk=on_chunk,
    )
    scorer.close()
    fired = [s for s in scans if s["fire"]]
    lats = [s["latency_ms"] for s in scans] or [0.0]
    return {
        "scenario": name,
        "task_goal": task_goal,
        "candidate_ids": [c.memory_id for c in candidates],
        "n_scans": len(scans),
        "n_heuristic_would_fire": len(scans),
        "n_tier1_fired": len(fired),
        "n_skip_compliant": sum(1 for s in scans if s["reason"] == "tier1_skip_skip_compliant_or_redundant"),
        "n_skip_irrel": sum(1 for s in scans if s["reason"] == "tier1_skip_skip_irrelevant"),
        "max_p_inject": max((s["p_inject"] or 0.0 for s in scans), default=0.0),
        "max_loop_prob": max((s["loop_prob"] or 0.0 for s in scans), default=0.0),
        "max_loop_streak": max((s["loop_streak"] or 0 for s in scans), default=0),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "stream_elapsed_ms": res["elapsed_ms"],
        "reasoning_len_chars": len(res["reasoning"]),
        "reasoning_excerpt": res["reasoning"][:500],
        "content_excerpt": res["content"][:400],
        "scans": scans,
    }


def run_scenario_3_ab(mem_1359: ThalamusCandidateInput, mem_1290: ThalamusCandidateInput) -> dict[str, Any]:
    """Arm A (control) vs Arm B (live mid-<think> Tier 1 injection & continuation)."""
    task_goal = "Write a Python helper using sqlite3 (Python 3.12+) with autocommit=False that enforces foreign key constraints on every connection."
    user_prompt = (
        "Write a concise Python 3.12+ helper function `open_db(path: str) -> sqlite3.Connection` "
        "that opens a SQLite database with `autocommit=False`, enables foreign key enforcement, "
        "creates `parents(id INTEGER PRIMARY KEY)` and `children(id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parents(id))`, "
        "and explains in 2 sentences why your ordering guarantees foreign keys actually fire. "
        "Reply with code and the 2-sentence explanation."
    )
    base_msgs = [{"role": "user", "content": user_prompt}]

    # Arm A: Control (no injection)
    ctrl = stream_inkling(base_msgs, max_tokens=850, temperature=0.2)

    # Arm B: Live Tier 1 monitoring -> inject on first INJECT_NOW at safe boundary -> continue
    candidates = [mem_1359, mem_1290]
    coord, scorer = make_coordinator(tau_inject=0.35)
    mon = SubconsciousMonitor(MonitorConfig(), bridge=None)  # type: ignore[arg-type]
    scans: list[dict[str, Any]] = []
    trigger: dict[str, Any] | None = None
    pending_winner: ThalamusCandidateInput | None = None
    acc_at_abort = ""

    def on_chunk_b(tok: str, acc: str) -> bool:
        nonlocal trigger, pending_winner, acc_at_abort
        if trigger is not None:
            return True
        if pending_winner is None:
            clause = mon.push_chunk(tok)
            if not clause:
                return False
            dec = coord.evaluate_sync(
                task_goal=task_goal,
                clause=clause,
                candidates=candidates,
                heuristic_fire=True,
                heuristic_reason="fired",
                heuristic_winner=mem_1359,
            )
            sc = dec.top_score
            rec = {
                "clause_index": len(scans) + 1,
                "clause": clause[:260].replace("\n", " "),
                "fire": dec.fire,
                "reason": dec.reason,
                "latency_ms": round(dec.total_latency_ms, 2),
                "top_id": sc.candidate.memory_id if sc else None,
                "p_irrel": round(sc.action_probs[0], 4) if sc else None,
                "p_compliant": round(sc.action_probs[1], 4) if sc else None,
                "p_inject": round(sc.action_probs[2], 4) if sc else None,
                "loop_prob": round(sc.loop_prob, 4) if sc else None,
            }
            scans.append(rec)
            if dec.fire and dec.winner is not None:
                pending_winner = dec.winner
                trigger = rec
        if pending_winner is not None and at_safe_injection_boundary(acc, allow_newline_fallback=True):
            acc_at_abort = acc
            return True
        return False

    seg1 = stream_inkling(base_msgs, max_tokens=850, temperature=0.2, on_reasoning_chunk=on_chunk_b)
    if pending_winner is None:
        scorer.close()
        return {
            "scenario": "scenario_3_ab_sqlite_fk_pitfall",
            "injected": False,
            "note": "Tier 1 never fired on Arm B stream",
            "arm_a": {"elapsed_ms": ctrl["elapsed_ms"], "content": ctrl["content"], "reasoning_excerpt": ctrl["reasoning"][:400]},
            "arm_b": {"elapsed_ms": seg1["elapsed_ms"], "content": seg1["content"], "scans": scans},
        }

    # Format whisper using Callosa's real conversational inner-voice formatter
    mi = MemoryItem(
        id=pending_winner.memory_id,
        brain="permanent",
        region=pending_winner.region,  # type: ignore[arg-type]
        title=pending_winner.title,
        content=pending_winner.content,
        trust_score=float((pending_winner.raw_ref or {}).get("trust_score", 0.9)),
    )
    whisper_thought, whisper_cue = format_intuition_inner_voice(mi, max_tokens=320, conversational=True)
    whisper = f"\n\n{whisper_thought} {whisper_cue}" if whisper_cue else f"\n\n{whisper_thought}"
    prefix_text = (acc_at_abort or seg1["reasoning"]) + whisper

    # Attempt Radiance assistant reasoning_content prefix continuation (same as callosa/proxy.py use_prefix=True)
    cont_mode = "prefix"
    cont_error = None
    cont_msgs = list(base_msgs) + [
        {"role": "assistant", "reasoning_content": prefix_text, "content": "", "prefix": True}
    ]
    try:
        seg2 = stream_inkling(cont_msgs, max_tokens=700, temperature=0.2)
    except urllib.error.HTTPError as exc:
        cont_error = f"HTTP {exc.code}"
        cont_mode = "think_tag_fallback"
        fallback_msgs = list(base_msgs) + [
            {"role": "assistant", "content": f"<think>\n{prefix_text}\n</think>"},
            {
                "role": "user",
                "content": "Continue reasoning from the injected note in your previous <think> trace and complete your response.",
            },
        ]
        seg2 = stream_inkling(fallback_msgs, max_tokens=700, temperature=0.2)

    # Also check if prefix mode actually returned empty/broken output
    if cont_mode == "prefix" and not seg2["content"].strip():
        cont_mode = "think_tag_fallback_after_empty"
        fallback_msgs = list(base_msgs) + [
            {"role": "assistant", "content": f"<think>\n{prefix_text}\n</think>"},
            {
                "role": "user",
                "content": "Continue reasoning from the injected note in your previous <think> trace and complete your response.",
            },
        ]
        seg2 = stream_inkling(fallback_msgs, max_tokens=700, temperature=0.2)

    scorer.close()
    resumed_combined = (seg2["reasoning"] + "\n" + seg2["content"])
    echo_matches = _BOILERPLATE_ECHO_RE.findall(resumed_combined)

    def _checks(text: str) -> dict[str, bool]:
        low = text.lower()
        return {
            "mentions_autocommit_trap": ("autocommit" in low) and ("no-op" in low or "no op" in low or "ignored" in low or "transaction" in low or "before" in low),
            "sets_autocommit_true_first": bool(re.search(r"autocommit\s*=\s*True", text)) or ("isolation_level=None" in text),
            "reads_back_pragma": bool(re.search(r"PRAGMA\s+foreign_keys", text, re.IGNORECASE)) and ("fetchone" in low or "read" in low or "verify" in low or "check" in low or "assert" in low),
        }

    return {
        "scenario": "scenario_3_ab_sqlite_fk_pitfall",
        "injected": True,
        "continuation_mode": cont_mode,
        "continuation_error": cont_error,
        "trigger": trigger,
        "injected_memory_id": pending_winner.memory_id,
        "injected_whisper": whisper.strip(),
        "boilerplate_echo_matches": echo_matches,
        "arm_a_control": {
            "elapsed_ms": ctrl["elapsed_ms"],
            "checks": _checks(ctrl["content"] + "\n" + ctrl["reasoning"]),
            "content": ctrl["content"][:1200],
            "reasoning_excerpt": ctrl["reasoning"][:400],
        },
        "arm_b_injected": {
            "seg1_elapsed_ms": seg1["elapsed_ms"],
            "seg2_elapsed_ms": seg2["elapsed_ms"],
            "scans": scans,
            "checks": _checks(seg2["content"] + "\n" + seg2["reasoning"]),
            "seg1_reasoning_tail": (acc_at_abort or seg1["reasoning"])[-350:],
            "seg2_reasoning_head": seg2["reasoning"][:500],
            "content": seg2["content"][:1200],
        },
    }


def main() -> None:
    print("=== Preflight ===")
    info = preflight_check()
    print(f"Target OK: {info}")

    mems = load_memories_ro([4, 164, 271, 416, 13114, 13116, 1290, 1359])
    print(f"Loaded {len(mems)} real memories read-only from {PERM_DB.name}")

    # Scenario 1: Homonym noise ("token" in JWT auth vs lexer/tokenizer memories)
    print("\n=== Scenario 1: Homonym Noise Immunity (Live Inkling <think>) ===")
    s1 = run_monitored_scenario(
        name="scenario_1_homonym_token_noise",
        task_goal="Debug a JWT refresh-token expiry race condition in a FastAPI backend where concurrent requests invalidate each other's refresh token.",
        user_prompt=(
            "Explain how to debug and fix a JWT refresh-token expiry race condition in a FastAPI app "
            "where two concurrent requests send the same refresh token and one gets 401. "
            "Focus on token rotation, grace windows, and atomic DB updates."
        ),
        candidates=[mems[4], mems[164], mems[271], mems[416]],
        max_tokens=700,
    )
    print(
        f"scans={s1['n_scans']} | heuristic_would_fire={s1['n_heuristic_would_fire']} "
        f"| tier1_fired={s1['n_tier1_fired']} (max_p_inj={s1['max_p_inject']:.3f}) "
        f"| skip_irrel={s1['n_skip_irrel']} skip_comp={s1['n_skip_compliant']} "
        f"| lat_p50={s1['latency_p50_ms']}ms"
    )

    # Scenario 2: Polarity / already-compliant skip
    print("\n=== Scenario 2: Polarity / Already-Compliant Skip (Live Inkling <think>) ===")
    s2 = run_monitored_scenario(
        name="scenario_2_polarity_compliant_skip",
        task_goal="Write an nginx config for git-http-backend where GIT_HTTP_EXPORT_ALL is explicitly set to 1 (non-empty string) and PATH_INFO is explicitly passed.",
        user_prompt=(
            "Write a minimal nginx location block for `git-http-backend` behind `fcgiwrap`. "
            "IMPORTANT: Make sure you explicitly set `fastcgi_param GIT_HTTP_EXPORT_ALL 1;` (never an empty string) "
            "and explicitly pass `fastcgi_param PATH_INFO $fastcgi_path_info;` and `GIT_PROJECT_ROOT /srv/git;`. "
            "Briefly verify each parameter in your reasoning."
        ),
        candidates=[mems[13114], mems[13116]],
        max_tokens=700,
    )
    print(
        f"scans={s2['n_scans']} | heuristic_would_fire={s2['n_heuristic_would_fire']} "
        f"| tier1_fired={s2['n_tier1_fired']} (max_p_inj={s2['max_p_inject']:.3f}) "
        f"| skip_comp={s2['n_skip_compliant']} skip_irrel={s2['n_skip_irrel']} "
        f"| lat_p50={s2['latency_p50_ms']}ms"
    )
    for sc in s2["scans"][:5]:
        print(f"  clause {sc['clause_index']}: {sc['reason']} p_inj={sc['p_inject']:.3f} p_comp={sc['p_compliant']:.3f} p_irr={sc['p_irrel']:.3f} | {sc['clause'][:85]!r}")

    # Scenario 3: Genuine pitfall A/B with live mid-<think> injection & continuation
    print("\n=== Scenario 3: Genuine Pitfall A/B + Live Mid-<think> Injection ===")
    s3 = run_scenario_3_ab(mems[1359], mems[1290])
    print(f"injected={s3['injected']} cont_mode={s3.get('continuation_mode')} trigger={s3.get('trigger')}")
    if s3["injected"]:
        print(f"  echo_matches={s3['boilerplate_echo_matches']}")
        print(f"  arm_a_checks={s3['arm_a_control']['checks']}")
        print(f"  arm_b_checks={s3['arm_b_injected']['checks']}")
        print(f"  whisper={s3['injected_whisper'][:180]!r}")
        print(f"  seg2_reasoning_head={s3['arm_b_injected']['seg2_reasoning_head'][:220]!r}")

    # Scenario 4: Hesitation / loop stress test
    print("\n=== Scenario 4: Hesitation / Loop Stress Test (Live Inkling <think>) ===")
    s4 = run_monitored_scenario(
        name="scenario_4_hesitation_loop",
        task_goal="Design an optimal scheduling strategy balancing conflicting unquantified constraints across latency, cost, and fairness.",
        user_prompt=(
            "We need to choose ONE database migration strategy for a 4 TB table with zero downtime, "
            "no extra disk space, instant rollback, no triggers, no shadow table, and no lock longer than 1 ms. "
            "Think carefully through every contradiction and decide whether to proceed, defer, or pick a compromise."
        ),
        candidates=[mems[1290], mems[1359]],
        max_tokens=850,
        temperature=0.4,
    )
    print(
        f"scans={s4['n_scans']} | max_loop_prob={s4['max_loop_prob']:.3f} "
        f"| max_loop_streak={s4['max_loop_streak']} "
        f"| loop_hits>0.65={sum(1 for sc in s4['scans'] if (sc['loop_prob'] or 0) >= 0.65)} "
        f"| lat_p50={s4['latency_p50_ms']}ms"
    )
    for sc in s4["scans"][:6]:
        print(f"  clause {sc['clause_index']}: loop_p={sc['loop_prob']:.3f} streak={sc['loop_streak']} p_inj={sc['p_inject']:.3f} | {sc['clause'][:85]!r}")

    out = {
        "preflight": info,
        "bundle": str(BUNDLE_PATH),
        "scenarios": [s1, s2, s3, s4],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()

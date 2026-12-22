"""End-to-end offline Locira brain training engine used by Brain Trainer.

Pipeline stages:
  1. sandbox   -> create isolated workspace & Locira brain DB (never touches ~/.locira/permanent)
  2. research  -> gather evidence from uploaded notes/files and/or training-time websearch
  3. distill   -> distill rich, 100% offline memories (with anti-pointer rewrite/reject enforcement)
  4. link_sleep-> link Hook -> Deep Reference nodes (`supports`) for Callosa [walk #ID] + Locira Sleep
  5. audit     -> run automated 0-leakage, pointer-rate, and richness audit
  6. export    -> save genesis.json + portable .ctxpack in /home/ai/Projects/Callosa/Brains/<slug>/
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

import websearch

REPO_ROOT = pathlib.Path("/home/ai/Projects/Callosa")
BRAINS_ROOT = REPO_ROOT / "Brains"
RUNS_ROOT = BRAINS_ROOT / "_trainer_runs"
SKILL_AUDIT = REPO_ROOT / ".agents" / "skills" / "locira-brain-builder" / "scripts" / "audit_brain.py"
LOCIRA_BIN = pathlib.Path(shutil.which("locira") or (pathlib.Path.home() / ".local" / "bin" / "locira"))

POINTER_RE = re.compile(
    r"(check the (?:docs?|documentation|manual|chart|table|band plan|reference)|"
    r"refer to (?:the |a )?(?:docs?|documentation|manual|chart|table|band plan|fcc|part 97 chart|official)|"
    r"consult (?:the |a )?(?:docs?|manual|chart|band plan|official)|"
    r"look up (?:the |a )?|see (?:the )?(?:official )?(?:chart|band plan|documentation|wiki(?:pedia)?))",
    re.IGNORECASE,
)

ANTI_POINTER_SYSTEM = (
    "STRICT NO-HOLLOW-POINTER RULE: Technical knowledge MUST work 100% offline with ZERO internet access. "
    "NEVER write hollow pointer stubs like 'check the docs', 'refer to a chart/table/band plan', 'consult a manual', or 'look up' "
    "instead of the real facts. ALWAYS embed exact formulas, numbers, constants, thresholds, parameter tables, mechanisms, and derivations directly. "
    "EXCEPTION: Preserve actionable operational endpoints/links when the address itself is the fact (e.g., local LAN IPs/ports like http://192.168.1.x:8080, "
    "127.0.0.1:8777, API endpoints, dashboards, web tools, status/news feeds, or curated lists) — always scrubbing embedded tokens/passwords."
)

PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "id": "fast",
        "label": "Fast",
        "badge": "~2–4 min",
        "description": "Quick compact brain (~40 rich offline memories) ideal for narrow topics or testing.",
        "method": "M6_callosa_native_hybrid",
        "target_memories": 40,
        "enable_websearch": True,
        "max_search_queries": 4,
        "max_pages_per_query": 2,
        "enable_links": True,
        "enable_sleep": False,
        "anti_pointer_strict": True,
        "min_words": 55,
        "max_words": 260,
    },
    "offline_mastery": {
        "id": "offline_mastery",
        "label": "Offline Mastery",
        "badge": "Recommended",
        "description": "Empirically proven M9 recipe: compact standalone pfc/neocortex fact & error-driven cards (<=1,020 chars for fast <180ms recall), zero amygdala noise, zero pointers, and Sleep off to preserve fresh trust=1.0.",
        "method": "M9_scaled_error_driven_facts",
        "target_memories": 120,
        "enable_websearch": True,
        "max_search_queries": 10,
        "max_pages_per_query": 3,
        "enable_links": True,
        "enable_sleep": False,
        "anti_pointer_strict": True,
        "min_words": 65,
        "max_words": 150,
    },
    "deep_research": {
        "id": "deep_research",
        "label": "Deep Research",
        "badge": "Thorough",
        "description": "Multi-cycle web research + error-driven gap synthesis + dense paired Hook→DeepRef graph + Sleep/Dream consolidation.",
        "method": "M7_curiosity_dream",
        "target_memories": 180,
        "enable_websearch": True,
        "max_search_queries": 14,
        "max_pages_per_query": 3,
        "enable_links": True,
        "enable_sleep": True,
        "anti_pointer_strict": True,
        "min_words": 70,
        "max_words": 360,
    },
}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "custom-brain").lower()).strip("-")
    return (s[:48] or "custom-brain")


def call_llm(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "",
    temperature: float = 0.2,
    max_tokens: int = 1600,
    timeout: float = 90.0,
) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return (data["choices"][0]["message"].get("content") or "").strip()


def _repair_json_escapes(s: str) -> str:
    # Escape backslashes for LaTeX/regex commands (\frac, \theta, \neq, \beta, \rho, \d, \s, \sqrt)
    return re.sub(r'\\(?!["\\/]|u[0-9a-fA-F]{4}|[bfnrt](?![a-zA-Z]))', r'\\\\', s)


def extract_json(text: str) -> dict | list | None:
    if not text:
        return None
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    candidates = [clean]
    m = re.search(r"(\{[\s\S]*\})", clean)
    if m:
        candidates.append(m.group(1))
    m2 = re.search(r"(\[[\s\S]*\])", clean)
    if m2:
        candidates.append(m2.group(1))
    for cand in candidates:
        for attempt in (cand, _repair_json_escapes(cand)):
            try:
                return json.loads(attempt, strict=False)
            except Exception:
                pass
    return None


def _run_locira(locira_home: pathlib.Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["LOCIRA_HOME"] = str(locira_home)
    env["LOCIRA_HOME_OVERRIDE"] = str(locira_home)
    return subprocess.run([str(LOCIRA_BIN), "--home", str(locira_home), *args], env=env, capture_output=True, text=True, timeout=timeout)


def _rewrite_pointer(cfg: dict, title: str, content: str) -> str:
    """Rewrite a memory containing a hollow pointer stub into a self-contained offline note,
    preserving legitimate operational links/local IPs when the address itself is useful."""
    try:
        out = call_llm(
            cfg["llm_base_url"],
            cfg["llm_model"],
            ANTI_POINTER_SYSTEM + " Output ONLY the rewritten plain-text note.",
            f"Rewrite this memory to eliminate hollow phrases like 'check the docs' or 'refer to chart' by embedding "
            f"the real facts, formulas, and numbers directly. Keep clean operational URLs or local LAN IPs/ports "
            f"only if the endpoint itself is useful data (never keep credential tokens in URLs):\n\n"
            f"TITLE: {title}\nCONTENT: {content}",
            api_key=cfg.get("llm_api_key", ""),
            temperature=0.1,
            max_tokens=700,
            timeout=60.0,
        )
        return out.strip() if out.strip() else POINTER_RE.sub("", content).strip()
    except Exception:
        return POINTER_RE.sub("", content).strip()


def run_training_pipeline(
    cfg: dict[str, Any],
    emit: Callable[[str, dict[str, Any]], None],
    cancel_evt: threading.Event,
) -> dict[str, Any]:
    """Run the full offline brain training pipeline in an isolated directory."""
    t0 = time.time()
    topic = (cfg.get("topic") or "").strip()
    if not topic:
        raise ValueError("Topic cannot be empty")
    slug = slugify(cfg.get("brain_id") or topic)
    out_dir = BRAINS_ROOT / "custom" / slug
    run_dir = RUNS_ROOT / f"{slug}_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    llm_url = cfg["llm_base_url"]
    llm_model = cfg["llm_model"]
    llm_key = cfg.get("llm_api_key", "")
    temp = float(cfg.get("temperature", 0.2))
    method = cfg.get("method", "M9_scaled_error_driven_facts")
    target_mems = max(4, min(800, int(cfg.get("target_memories", 120))))
    enable_web = bool(cfg.get("enable_websearch", True))
    enable_links = bool(cfg.get("enable_links", True))
    enable_sleep = bool(cfg.get("enable_sleep", False))
    strict_ptr = bool(cfg.get("anti_pointer_strict", True))
    min_w = int(cfg.get("min_words", 65))
    max_w = int(cfg.get("max_words", 150))
    max_q = max(1, min(20, int(cfg.get("max_search_queries", 6))))
    max_p = max(1, min(5, int(cfg.get("max_pages_per_query", 2))))
    provider = cfg.get("websearch_provider", "duckduckgo")
    ws_key = cfg.get("websearch_api_key", "")
    searxng_url = cfg.get("searxng_url", "")
    user_notes = (cfg.get("notes_text") or "").strip()

    def log(msg: str) -> None:
        emit("log", {"msg": msg, "ts": time.time()})

    def check_cancel() -> None:
        if cancel_evt.is_set():
            raise InterruptedError("Training run cancelled by user")

    # ---------------- STAGE 1: SANDBOX ----------------
    emit("stage", {"stage": "sandbox", "pct": 8, "label": "Setting up isolated brain sandbox"})
    db_dir = out_dir / "brain_db"
    if db_dir.exists() and cfg.get("overwrite", True):
        shutil.rmtree(db_dir, ignore_errors=True)
    db_dir.mkdir(parents=True, exist_ok=True)
    iso_home = run_dir / "locira_home"
    iso_home.mkdir(parents=True, exist_ok=True)
    # Symlink ONNX models from live ~/.locira/models if available
    live_models = pathlib.Path.home() / ".locira" / "models"
    if live_models.exists() and not (iso_home / "models").exists():
        try:
            (iso_home / "models").symlink_to(live_models)
        except Exception:
            pass
    # Write local config.toml pointing sleep to user's chosen LLM
    (iso_home / "config.toml").write_text(
        f'[inference]\nprovider = "cpu_builtin"\nembed_model = "BAAI/bge-small-en-v1.5"\nrerank_model = "ms-marco-MiniLM-L-6-v2"\n\n'
        f'[sleep]\nprovider = "switchgear"\nmodel = "{llm_model}"\napi_base = "{llm_url}"\napi_key = "{llm_key}"\nmax_items_per_run = 150\ntemperature = 0.25\ntimeout_secs = 180\n\n'
        f'[sleep.window]\nstart_hour = 0\nend_hour = 24\n\n'
        f'[attention]\nenabled = false\n[ambient]\nenabled = false\n[rsi]\nenabled = false\n',
        encoding="utf-8",
    )
    log(f"Created isolated sandbox at {out_dir}")

    # ---------------- STAGE 2: RESEARCH ----------------
    check_cancel()
    emit("stage", {"stage": "research", "pct": 22, "label": "Gathering offline study material"})
    evidence_blocks: list[dict[str, str]] = []
    if user_notes:
        words = user_notes.split()
        for i in range(0, len(words), 320):
            chunk = " ".join(words[i : i + 360])
            if len(chunk) >= 40:
                evidence_blocks.append({"title": f"Local notes chunk {i // 320 + 1}", "text": chunk})
        log(f"Loaded {len(evidence_blocks)} chunks from provided local notes")

    subtopics: list[str] = []
    try:
        sp_raw = call_llm(
            llm_url, llm_model,
            "Output ONLY valid JSON.",
            f"List {max_q} specific, high-yield subtopics and concrete quantitative queries needed to master '{topic}' "
            f"completely offline (formulas, rules, thresholds, common traps, worked examples).\n"
            f'Return JSON: {{"queries": ["q1", "q2", ...]}}',
            api_key=llm_key, temperature=0.2, max_tokens=500, timeout=45.0,
        )
        sp_obj = extract_json(sp_raw)
        if isinstance(sp_obj, dict) and isinstance(sp_obj.get("queries"), list):
            subtopics = [str(x).strip() for x in sp_obj["queries"] if str(x).strip()][:max_q]
    except Exception as e:
        log(f"Subtopic planner note: {e}")
    if not subtopics:
        subtopics = [f"{topic} core formulas rules", f"{topic} common mistakes edge cases", f"{topic} worked examples quantitative table"][:max_q]
    log(f"Planned {len(subtopics)} study subtopics")

    if enable_web:
        fetched_urls: set[str] = set()
        for qi, q in enumerate(subtopics):
            check_cancel()
            log(f"Web research ({provider}) [{qi + 1}/{len(subtopics)}]: {q}")
            hits = websearch.web_search(q, provider=provider, api_key=ws_key, searxng_url=searxng_url, max_results=max_p + 2)
            got_here = 0
            for h in hits:
                if got_here >= max_p:
                    break
                u = h.get("url", "")
                if not u or u in fetched_urls:
                    continue
                fetched_urls.add(u)
                txt = websearch.fetch_page_text(u, max_chars=4500)
                if len(txt) >= 180:
                    evidence_blocks.append({"title": h.get("title", q), "text": txt})
                    got_here += 1
                elif len(h.get("snippet", "")) >= 80:
                    evidence_blocks.append({"title": h.get("title", q), "text": h["snippet"]})
                    got_here += 1
            emit("stage", {"stage": "research", "pct": 22 + int(18 * (qi + 1) / len(subtopics)), "label": f"Researched {qi + 1}/{len(subtopics)} subtopics ({len(evidence_blocks)} sources)"})
    else:
        log("Websearch disabled — distilling strictly from local notes & model self-knowledge")

    # Fallback: if no web pages & no notes, synthesize foundational briefs directly per subtopic
    if not evidence_blocks:
        for q in subtopics:
            evidence_blocks.append({"title": q, "text": f"Topic focus for offline mastery: {topic} — {q}. Provide exact formulas, numbers, definitions, thresholds, worked examples, and common failure modes."})

    # ---------------- STAGE 3: DISTILL OFFLINE KNOWLEDGE ----------------
    check_cancel()
    emit("stage", {"stage": "distill", "pct": 42, "label": "Distilling 100% offline self-contained memories"})
    pair_mode = method in ("M5_graph_sleep", "M6_callosa_native_hybrid", "M7_curiosity_dream") and enable_links
    n_pairs = max(2, target_mems // 2) if pair_mode else target_mems
    stored_memories: list[dict[str, Any]] = []
    edges: list[tuple[int, int, str]] = []
    ptr_rewrites = 0

    def _next_evidence(idx: int) -> str:
        b = evidence_blocks[idx % len(evidence_blocks)]
        return f"SOURCE ({b['title']}):\n{b['text'][:3200]}"

    for i in range(n_pairs):
        check_cancel()
        ev = _next_evidence(i)
        pct = 42 + int(36 * (i + 1) / n_pairs)
        if pair_mode:
            prompt = (
                f"From the {topic} evidence below, create ONE Callosa-native paired offline memory pack:\n"
                f"1) HOOK (concise 2-3 sentences): Title packed with exact domain keywords, symbols, and units. "
                f"Sentence 1 states the exact rule/formula/number directly in plain natural prose (ZERO TRIGGER:/FIX: labels). "
                f"Sentence 2 names the subtle mistake to avoid.\n"
                f"2) DEEP_REF (thorough multi-paragraph offline reference): Complete self-contained reference with exact formulas, "
                f"tables/thresholds, worked example or derivation, and contrasting edge cases.\n\n{ev}\n\n"
                f'Return JSON: {{"hook": {{"brain_region": "amygdala"|"basal_ganglia", "title": "...", "content": "...", "tags": ["t1","t2"]}}, '
                f'"ref": {{"brain_region": "pfc"|"neocortex", "title": "...", "content": "...", "tags": ["t1","t2"]}}}}'
            )
            try:
                raw = call_llm(llm_url, llm_model, ANTI_POINTER_SYSTEM + " Output ONLY valid JSON.", prompt, api_key=llm_key, temperature=temp, max_tokens=3600, timeout=120.0)
                obj = extract_json(raw)
                if not isinstance(obj, dict) or not isinstance(obj.get("hook"), dict) or not isinstance(obj.get("ref"), dict):
                    log(f"Distill pack {i+1}: invalid/truncated JSON (len={len(raw)})")
                    continue
                hk, rf = obj["hook"], obj["ref"]
                hc = re.sub(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:\s*", "", str(hk.get("content", "")), flags=re.IGNORECASE).strip()
                rc = str(rf.get("content", "")).strip()
                ht = str(hk.get("title", f"{topic} rule {i+1}")).strip()[:120]
                rt = str(rf.get("title", f"{topic} reference {i+1}")).strip()[:140]
                if strict_ptr and POINTER_RE.search(hc):
                    hc = _rewrite_pointer(cfg, ht, hc); ptr_rewrites += 1
                if strict_ptr and POINTER_RE.search(rc):
                    rc = _rewrite_pointer(cfg, rt, rc); ptr_rewrites += 1
                if len(hc) < 30 or len(rc) < 60:
                    continue
                hk_id = len(stored_memories) + 1
                rf_id = hk_id + 1
                hreg = "basal_ganglia" if str(hk.get("brain_region", "")).lower() == "basal_ganglia" else "amygdala"
                rreg = "neocortex" if str(rf.get("brain_region", "")).lower() == "neocortex" else "pfc"
                hm = {"id": hk_id, "brain_region": hreg, "kind": "warning" if hreg == "amygdala" else "playbook", "title": ht, "content": hc, "tags": [slug, "hook"] + [str(t) for t in (hk.get("tags") or [])[:3]]}
                rm = {"id": rf_id, "brain_region": rreg, "kind": "rule" if rreg == "pfc" else "fact", "title": rt, "content": rc, "tags": [slug, "deep_ref"] + [str(t) for t in (rf.get("tags") or [])[:3]]}
                stored_memories.extend([hm, rm])
                edges.append((hk_id, rf_id, "supports"))
                emit("memory", hm)
                emit("memory", rm)
            except Exception as e:
                log(f"Distill pack {i+1} skipped: {e}")
        else:
            prompt = (
                f"Create ONE complete, standalone, self-contained offline memory card for '{topic}' (one compact dense paragraph, "
                f"under 1,000 characters so local reranking stays under 180ms). Include exact formulas, numbers, definitions, "
                f"thresholds, and edge cases directly. Use 'pfc' for formulas/rules/tables/thresholds and 'neocortex' for mechanisms "
                f"(reserve 'amygdala' only for severe safety traps — avoid bulk warnings).\n\n{ev}\n\n"
                f'Return JSON: {{"brain_region": "pfc"|"neocortex", "title": "<Canonical Concept Name>", "content": "...", "tags": ["t1","t2","t3"]}}'
            )
            try:
                raw = call_llm(llm_url, llm_model, ANTI_POINTER_SYSTEM + " Output ONLY valid JSON.", prompt, api_key=llm_key, temperature=temp, max_tokens=2200, timeout=120.0)
                obj = extract_json(raw)
                if not isinstance(obj, dict) or not obj.get("content"):
                    log(f"Distill item {i+1}: invalid/truncated JSON (len={len(raw)})")
                    continue
                t = str(obj.get("title", f"{topic} note {i+1}")).strip()[:120]
                c = str(obj.get("content", "")).strip()
                if strict_ptr and POINTER_RE.search(c):
                    c = _rewrite_pointer(cfg, t, c); ptr_rewrites += 1
                if len(c) > 1020:
                    sents = re.split(r"(?<=[.!?])\s+", c)
                    trimmed: list[str] = []
                    for s in sents:
                        if sum(len(x) + 1 for x in trimmed) + len(s) <= 1020 or not trimmed:
                            trimmed.append(s)
                        else:
                            break
                    c = " ".join(trimmed).strip()
                reg = str(obj.get("brain_region", "pfc")).lower()
                if method in ("M9_scaled_error_driven_facts", "M10_web_researched_mastery"):
                    reg = "neocortex" if reg == "neocortex" else "pfc"
                elif reg not in ("pfc", "amygdala", "basal_ganglia", "neocortex"):
                    reg = "pfc"
                kmap = {"amygdala": "warning", "pfc": "rule", "basal_ganglia": "playbook", "neocortex": "fact"}
                m = {"id": len(stored_memories) + 1, "brain_region": reg, "kind": kmap[reg], "title": t, "content": c, "tags": [slug] + [str(x) for x in (obj.get("tags") or [])[:3]]}
                stored_memories.append(m)
                emit("memory", m)
            except Exception as e:
                log(f"Distill item {i+1} skipped: {e}")
        emit("stage", {"stage": "distill", "pct": pct, "label": f"Learned {len(stored_memories)} offline memories ({ptr_rewrites} pointer rewrites)"})

    # Add meta:genesis provenance record (excluded from subconscious interrupts by Callosa)
    stored_memories.append({
        "id": len(stored_memories) + 1,
        "brain_region": "neocortex",
        "kind": "fact",
        "title": f"Brain Genesis & Build Recipe (meta:genesis): {slug}",
        "content": (
            f"[PROVENANCE ONLY — NON-OPERATIONAL] Brain: {slug} | Topic: {topic} | Method: {method} | "
            f"Model: {llm_model} | Websearch: {provider if enable_web else 'off'} | "
            f"Memories: {len(stored_memories)} | Links: {len(edges)} | Pointer Rewrites: {ptr_rewrites}."
        ),
        "tags": ["meta:genesis", "provenance", "brain_build_recipe", slug],
    })

    # Write memories.jsonl
    mems_path = out_dir / "memories.jsonl"
    with open(mems_path, "w", encoding="utf-8") as f:
        for m in stored_memories:
            f.write(json.dumps(m) + "\n")

    # ---------------- STAGE 4: INGEST, LINK & SLEEP ----------------
    check_cancel()
    emit("stage", {"stage": "link_sleep", "pct": 82, "label": "Ingesting into Locira, linking graph & running Sleep"})
    id_map: dict[int, int] = {}
    for m in stored_memories:
        r = _run_locira(
            iso_home, "--direct", "--project", str(db_dir), "--json",
            "remember", "--permanent", "--kind", m["kind"], "--title", m["title"], "--content", m["content"],
        )
        if r.returncode == 0:
            try:
                out_obj = json.loads(r.stdout)
                if out_obj.get("id"):
                    id_map[m["id"]] = int(out_obj["id"])
            except Exception:
                pass
    log(f"Ingested {len(id_map)}/{len(stored_memories)} memories into isolated Locira DB")

    db_file = db_dir / "permanent" / "brain.db"
    if not db_file.exists():
        # Locate DB created by --project / --home
        found = list(iso_home.rglob("*.db")) + list(db_dir.rglob("*.db"))
        if found:
            db_file = found[0]

    edges_written = 0
    if enable_links and edges and db_file.exists():
        con = sqlite3.connect(str(db_file))
        try:
            now = int(time.time())
            rows = []
            for s, d, rel in edges:
                rs, rd = id_map.get(s), id_map.get(d)
                if rs and rd:
                    rows.append((rs, rd, rel, 1.0, "brain_trainer", now, "hook_to_deep_ref"))
            if rows:
                con.executemany(
                    "INSERT OR IGNORE INTO edges (src_id, dst_id, rel, weight, origin, created_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
                con.commit()
                edges_written = len(rows)
        except Exception as e:
            log(f"Graph link warning: {e}")
        finally:
            con.close()
        log(f"Linked {edges_written} Hook → Deep Reference edges for [walk #ID]")

    sleep_ok = None
    if enable_sleep:
        rs = _run_locira(iso_home, "--direct", "--project", str(db_dir), "sleep", timeout=120)
        sleep_ok = (rs.returncode == 0)
        log(f"Locira Sleep finished (ok={sleep_ok})")

    # ---------------- STAGE 5: AUDIT ----------------
    check_cancel()
    emit("stage", {"stage": "audit", "pct": 92, "label": "Auditing anti-pointer & offline richness"})
    audit_rep: dict[str, Any] = {}
    if SKILL_AUDIT.exists():
        ra = subprocess.run(
            [sys.executable, str(SKILL_AUDIT), "--jsonl", str(mems_path), "--json"],
            capture_output=True, text=True, timeout=30,
        )
        try:
            audit_rep = json.loads(ra.stdout)
        except Exception:
            audit_rep = {"items": len(stored_memories), "edges": edges_written}
    audit_rep["edges"] = max(audit_rep.get("edges", 0), edges_written)
    log(f"Audit: {audit_rep.get('items', 0)} items | avg {audit_rep.get('avg_words', 0)} words | pointer rate {audit_rep.get('pointer_rate', 0)*100:.1f}%")

    # ---------------- STAGE 6: EXPORT .CTXPACK ----------------
    emit("stage", {"stage": "export", "pct": 97, "label": "Exporting portable .ctxpack bundle"})
    pack_path = out_dir / f"{slug}.ctxpack"
    rp = _run_locira(
        iso_home, "--direct", "--project", str(db_dir), "pack", "export", str(pack_path),
        "--pack-id", slug, "--domain", slug, "--summary", f"Offline brain for {topic} ({method})",
        timeout=60,
    )
    if not pack_path.exists():
        log(f"Pack export note: {rp.stderr[:200]} {rp.stdout[:200]}")

    elapsed = round(time.time() - t0, 1)
    genesis = {
        "brain_id": slug,
        "topic": topic,
        "method": method,
        "model": llm_model,
        "llm_base_url": llm_url,
        "engine": cfg.get("sandbox_engine", "local_isolated"),
        "websearch_provider": provider if enable_web else "disabled",
        "items": len(stored_memories),
        "edges": edges_written,
        "avg_words": audit_rep.get("avg_words", 0),
        "avg_literals": audit_rep.get("avg_literals", 0),
        "pointer_rate": audit_rep.get("pointer_rate", 0),
        "pointer_rewrites": ptr_rewrites,
        "sleep_ok": sleep_ok,
        "audit": audit_rep,
        "ctxpack_path": str(pack_path) if pack_path.exists() else "",
        "ctxpack_bytes": pack_path.stat().st_size if pack_path.exists() else 0,
        "elapsed_s": elapsed,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "genesis.json").write_text(json.dumps(genesis, indent=2), encoding="utf-8")
    emit("done", genesis)
    emit("stage", {"stage": "export", "pct": 100, "label": f"Complete! Exported {slug}.ctxpack ({elapsed}s)"})
    return genesis

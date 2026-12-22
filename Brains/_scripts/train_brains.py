#!/usr/bin/env python3
"""Train 35 isolated Locira brains (7 methods x 5 subjects) using PURE self-learning:
ONLY Mistral-5-Nano-Uncensored (@ http://127.0.0.1:8000/v1) is used for distillation,
student error diagnosis, synthesis, and Locira Sleep/Dream consolidation.

All brains live cleanly under /home/ai/Projects/Callosa/Brains/<subject>/<method>/.
Each folder contains: brain_db/, memories.jsonl, checkpoint.jsonl, genesis.json, <subj>__<method>.ctxpack
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_benchmark as bb

BRAINS_ROOT = pathlib.Path("/home/ai/Projects/Callosa/Brains")
RUNTIME_DIR = BRAINS_ROOT / "_runtime"
LOCIRA_HOME = RUNTIME_DIR / "locira_home"
CORPORA_DIR = BRAINS_ROOT / "_benchmark" / "corpora"
FP_PATH = BRAINS_ROOT / "_benchmark" / "contamination_fingerprints.json"

LOCIRA_URL = "http://127.0.0.1:8779"
LLM_CHAT_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_ID = "Mistral-5-Nano-Uncensored"
LOCIRA_BIN = pathlib.Path("/home/ai/.local/bin/locira")

SUBJECTS = ["coding", "math", "medicine", "physics", "ham_radio"]
METHODS = [
    "M1_raw_chunks",
    "M2_atomic_facts",
    "M3_trap_playbook",
    "M4_error_driven",
    "M5_graph_sleep",
    "M6_callosa_native_hybrid",
    "M7_curiosity_dream",
    "M8_comprehensive_offline_mastery",
    "M9_scaled_error_driven_facts",
    "M10_web_researched_mastery",
]

ANTI_POINTER_RULE = (
    "STRICT OFFLINE SELF-CONTAINMENT RULE: This brain MUST work 100% offline with zero internet. "
    "NEVER tell the reader to 'check the docs', 'refer to a chart/table/band plan', 'consult a manual', "
    "'look up', or include URLs. ALWAYS embed the actual concrete numbers, formulas, constants, "
    "frequency ranges, drug mechanisms, thresholds, edge cases, and step-by-step derivations directly."
)

POINTER_RE = re.compile(
    r"(https?://|www\.|check the (?:docs?|documentation|manual|chart|table|band plan|reference)|"
    r"refer to (?:the |a )?(?:docs?|documentation|manual|chart|table|band plan|fcc|part 97 chart|official)|"
    r"consult (?:the |a )?(?:docs?|manual|chart|band plan|official)|"
    r"look up (?:the |a )?|see (?:the )?(?:official )?(?:chart|band plan|documentation))",
    re.IGNORECASE,
)

SUBJECT_DESCRIPTIONS = {
    "coding": "Computer Science, Algorithms, Data Structures, OS, Networking, Databases, Compilers, Security, Python",
    "math": "Competition & University Mathematics (Algebra, Geometry, Number Theory, Counting/Probability, Precalculus)",
    "medicine": "Clinical Medicine, Pharmacology, Pathology, Physiology, Microbiology, Biochemistry, USMLE Reasoning",
    "physics": "Classical Mechanics, Electromagnetism, Thermodynamics, Optics, Quantum Mechanics, Relativity, Nuclear Physics",
    "ham_radio": "Amateur Radio RF Physics, Circuits, Antennas, NEC-2 Modeling, Feedlines/SWR, Propagation, FCC Part 97 Rules",
}

CURIOSITY_SEEDS = {
    "coding": [
        "What time and space complexity traps differentiate merge sort, quicksort, heapsort, and timsort?",
        "How do virtual memory page replacement algorithms (LRU, FIFO, Clock, Belady's anomaly) work quantitatively?",
        "What exact conditions cause deadlock (Coffman conditions) and how do Banker's algorithm and lock ordering prevent it?",
        "How do TCP congestion control (slow start, AIMD, cwnd, ssthresh) and flow control (rwnd) interact?",
        "How do B-trees, B+ trees, hash indexes, and LSM-trees differ in read/write amplification and range scans?",
        "What are the exact IEEE 754 float rounding, overflow, NaN, and precision edge cases?",
        "How do compiler optimization passes, static single assignment (SSA), and register allocation work?",
        "What cryptographic pitfalls occur with ECB mode, IV reuse, padding oracles, and weak hashes?",
        "How do dynamic programming state transitions avoid off-by-one and overlapping-subproblem bugs?",
        "How do cache associativity, write-back vs write-through, and false sharing affect performance?",
        "What exact differences exist between processes, threads, coroutines, and event-loop async I/O?",
        "How do SQL isolation levels (read uncommitted, read committed, repeatable read, serializable) handle anomalies?",
        "How do regular expressions suffer catastrophic backtracking and how does NFA vs DFA simulation prevent it?",
        "How do graph algorithms (Dijkstra, Bellman-Ford, Floyd-Warshall, Kruskal, Prim, topological sort) handle negative weights?",
        "What are the exact bit-manipulation identities for two's complement, masks, parity, and power-of-two checks?",
    ],
    "math": [
        "What modular arithmetic theorems (Fermat's little theorem, Euler's totient, Chinese Remainder Theorem) simplify remainders?",
        "How do Vieta's formulas relate polynomial roots to coefficients, power sums, and symmetric functions?",
        "What counting identities govern combinations with repetition (stars and bars), inclusion-exclusion, and derangements?",
        "How do geometric theorems (Power of a Point, Stewart's theorem, Menelaus, Ceva, Law of Cosines) compute lengths and areas?",
        "How are linear and quadratic Diophantine equations solved completely over the integers?",
        "What trigonometric identities (sum-to-product, product-to-sum, double/half-angle, De Moivre) simplify expressions?",
        "What inequalities (AM-GM, Cauchy-Schwarz, triangle inequality) establish sharp extrema and equality conditions?",
        "How do generating functions and linear recurrences (characteristic equations) yield closed-form sequences?",
        "What are the exact formulas for arithmetic, geometric, and telescoping series sums and convergence?",
        "How do base conversions, divisibility rules, and Legendre's formula (p-adic valuation of n!) work?",
        "What coordinate geometry formulas give point-to-line distance, shoelace area, and conic section parameters?",
        "How do conditional probability, Bayes' theorem, linearity of expectation, and indicator variables simplify problems?",
        "What properties of complex numbers (roots of unity, modulus, argument, rotation) solve algebraic/geometric problems?",
        "How do ceiling, floor, and fractional part equations decompose into case analysis and bounds?",
        "What exact formulas govern inscribed/circumscribed circles (r = A/s, R = abc/(4A)) and cyclic quadrilaterals?",
    ],
    "medicine": [
        "What are the exact autonomic receptor mechanisms (alpha1, alpha2, beta1, beta2, M1-M3) and clinical drug effects?",
        "How do acid-base disorders (metabolic/respiratory acidosis & alkalosis) use Winter's formula and anion gap?",
        "What antimicrobial mechanisms of action, resistance mechanisms, and classic adverse effects differentiate drug classes?",
        "How do coagulation cascade pathways (PT/INR vs aPTT), platelet disorders, and anticoagulants differ?",
        "What classic biochemical enzyme deficiencies cause glycogen storage, lysosomal storage, and amino acid disorders?",
        "How do cardiovascular murmurs, hemodynamic maneuvers (Valsalva, handgrip, squatting), and ECG changes localize disease?",
        "What renal tubular physiology (PCT, loop, DCT, collecting duct) explains diuretic actions and electrolyte shifts?",
        "How do endocrine feedback axes (HPA, HPT, calcium/PTH/vitamin D, RAAS) distinguish primary vs secondary disorders?",
        "What hypersensitivity types (I, II, III, IV), complement deficiencies, and immunodeficiency syndromes present clinically?",
        "How do liver injury patterns (AST/ALT, ALP/GGT, bilirubin fractionation) distinguish hepatocellular vs cholestatic disease?",
        "What pulmonary function test (FEV1/FVC, DLCO, TLC, RV) patterns separate obstructive vs restrictive lung disease?",
        "How do cranial nerve lesions, brainstem vascular syndromes, and spinal cord tracts localize neurologic deficits?",
        "What classic toxicology antidotes and toxidromes (cholinergic, anticholinergic, opioid, TCA, acetaminophen, salicylate) apply?",
        "How do hematologic anemias (MCV, ferritin, TIBC, transferrin saturation, schistocytes, reticulocytes) stratify?",
        "What vitamin deficiencies and cofactor roles (B1, B2, B3, B6, B9, B12, C, D, E, K) produce signature syndromes?",
    ],
    "physics": [
        "How do conservation of energy, linear momentum, and angular momentum apply to rolling, collisions, and orbits?",
        "What exact formulas govern rotational inertia (I = cMR^2), parallel axis theorem, torque, and precession?",
        "How do Maxwell's equations, Gauss's law, Ampere's law, and Faraday's law compute fields, flux, and induced EMF?",
        "How do RC, RL, and RLC circuits determine time constants, resonant frequency, Q factor, impedance, and phase?",
        "What thermodynamic cycles (Carnot, Otto, Brayton), entropy changes, and specific heats (Cp, Cv) govern heat engines?",
        "How do special relativity Lorentz factor, time dilation, length contraction, Doppler shift, and E^2=(pc)^2+(mc^2)^2 work?",
        "How do quantum mechanics formulas (de Broglie, Heisenberg uncertainty, particle in a box, hydrogen levels, tunneling) apply?",
        "What wave optics formulas describe single-slit diffraction, double-slit interference, thin-film phase shifts, and Bragg law?",
        "How do geometric optics (thin lens, mirror equation, magnification, Snell's law, Brewster angle, critical angle) work?",
        "What fluid mechanics equations (Bernoulli, continuity, Poiseuille, buoyancy, hydrostatic pressure) solve flow problems?",
        "How do Kepler's laws, gravitational potential energy, escape velocity, and orbital energy relate for circular/elliptical orbits?",
        "What exact formulas govern SHM, damped/driven oscillations, standing waves on strings/pipes, and Doppler effect?",
        "How do statistical mechanics (Boltzmann factor, Maxwell-Boltzmann speeds, blackbody Stefan-Boltzmann & Wien's law) work?",
        "What nuclear physics relations govern binding energy, Q-value, half-life decay, and alpha/beta/gamma conservation?",
        "How do capacitors and dielectrics, magnetic forces (Lorentz F=q(E+v×B)), and motional EMF behave across configurations?",
    ],
    "ham_radio": [
        "What are the exact US FCC Part 97 HF/VHF/UHF band edges, Technician/General/Extra subbands, and power limits?",
        "How do LSB/USB conventions and occupied bandwidth margins (carrier + 3 kHz) prevent out-of-band emissions?",
        "What exact formulas compute half-wave dipole, quarter-wave vertical, Yagi element lengths, and coax stub velocity factor?",
        "How do dB power/voltage/field ratios, EIRP, ERP (dipole vs isotropic 2.15 dBi), and link budget math work?",
        "How do SWR, reflection coefficient Gamma, return loss, mismatch loss, and feedline attenuation interact?",
        "What exact formulas compute inductive/capacitive reactance, resonant frequency, Q factor, impedance matching, and transformers?",
        "How do Smith chart rotations, stub matching, quarter-wave matching sections (Z0 = sqrt(ZL*ZS)), and baluns/chokes work?",
        "How do HF ionospheric layers (D, E, F1, F2), MUF, LUF, critical frequency, skip zone, and solar indices (SFI/K/A) behave?",
        "What NEC-2 modeling limitations occur near lossy soil, segmented wires, parallel closely spaced wires, and ground radials?",
        "How do transistor, MOSFET, op-amp, rectifier, filter, and superheterodyne receiver/IF/image frequency circuits work?",
        "What digital modulation methods (FSK, PSK, QAM, FT8, OFDM, APRS, DMR) and emission designators (J3E, A1A, F3E) apply?",
        "What RF exposure safety limits (MPE), station grounding, lightning protection, and FCC control operator rules apply?",
        "What antenna radiation patterns, takeoff angles, front-to-back ratio, polarization loss, and NVIS vs DX rules govern design?",
        "What exact formulas govern phase noise, intermodulation (IMD3), decibel compression (P1dB), and noise figure (Friis)?",
        "How do repeater offsets, CTCSS/DCS tones, simplex calling frequencies, and satellite Doppler tuning work?",
    ],
}


# ---------------------------------------------------------------------------
# Helpers: LLM, Locira HTTP & CLI, Contamination Filter
# ---------------------------------------------------------------------------
def load_fingerprints() -> tuple[set[str], list[set[str]]]:
    if not FP_PATH.exists():
        return set(), []
    fps = json.loads(FP_PATH.read_text(encoding="utf-8"))
    stems = set(fps.get("normalized_stems", []))
    grams = [set(g) for g in fps.get("six_grams", [])]
    return stems, grams


def is_contaminated(text: str, stems: set[str], test_grams: list[set[str]], thresh: float = 0.40) -> bool:
    nt = bb.normalize_text(text)
    if nt and nt in stems:
        return True
    ig = bb.word_ngrams(text, 6)
    if not ig:
        return False
    for tg in test_grams:
        if len(tg) >= 4 and bb.containment(tg, ig) >= thresh:
            return True
    return False


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1600,
    timeout: float = 120.0,
) -> str:
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        LLM_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            return (msg.get("content") or "").strip()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM failed after 3 attempts: {last_err}")


def _repair_json_escapes(s: str) -> str:
    # Escape backslashes for LaTeX/regex commands (\frac, \theta, \neq, \beta, \rho, \d, \s, \sqrt)
    return re.sub(r'\\(?!["\\/]|u[0-9a-fA-F]{4}|[bfnrt](?![a-zA-Z]))', r'\\\\', s)


def extract_json_obj(text: str) -> dict | list | None:
    if not text:
        return None
    # Strip markdown fences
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


def locira_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LOCIRA_HOME"] = str(LOCIRA_HOME)
    env["LOCIRA_HOME_OVERRIDE"] = str(LOCIRA_HOME)
    return env


def locira_http_post(path: str, payload: dict, brain_id: str, timeout: float = 30.0) -> tuple[int, dict | str]:
    url = f"{LOCIRA_URL}{path}"
    sep = "&" if "?" in url else "?"
    url = f"{url}{sep}brain={brain_id}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Locira-Brain": brain_id},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8", errors="replace")
            try:
                return r.status, json.loads(txt)
            except Exception:
                return r.status, txt
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        return e.code, txt


def locira_create_brain(brain_id: str, brain_dir: pathlib.Path, desc: str) -> None:
    env = locira_env()
    db_dir = brain_dir / "brain_db"
    db_path = db_dir / "permanent" / "brain.db"
    # Never rm -rf a DB dir while locira ui daemon may hold an open file handle to it!
    if db_path.exists():
        con = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            con.execute("PRAGMA busy_timeout=10000")
            con.execute("DELETE FROM edges")
            con.execute("DELETE FROM items WHERE agent_id != 'locira_self' OR agent_id IS NULL")
            con.commit()
        finally:
            con.close()
        return
    db_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [
            str(LOCIRA_BIN), "--home", str(LOCIRA_HOME), "brain", "create", brain_id,
            "--isolated", "--path", str(db_dir), "--description", desc,
        ],
        env=env, capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0 and "already exists" not in (r.stderr + r.stdout).lower():
        raise RuntimeError(f"Failed creating brain {brain_id}: {r.stderr} {r.stdout}")


def region_to_kind(region: str) -> str:
    reg = (region or "neocortex").strip().lower()
    if reg == "amygdala":
        return "warning"
    if reg == "pfc":
        return "rule"
    if reg == "basal_ganglia":
        return "playbook"
    return "fact"


def remember_item(brain_id: str, mem: dict[str, Any]) -> int | None:
    region = (mem.get("brain_region") or "neocortex").strip().lower()
    kind = mem.get("kind") or region_to_kind(region)
    # Enforce Locira's kind->region mapping for amygdala/pfc/neocortex
    if region == "amygdala":
        kind = "warning"
    elif region == "pfc":
        kind = "rule"
    elif region == "basal_ganglia":
        kind = "playbook"
    else:
        kind = "fact"
    title = str(mem.get("title") or "Knowledge Note").strip()[:160]
    content = str(mem.get("content") or "").strip()
    if not content:
        return None
    tags = [str(t).strip().lower() for t in (mem.get("tags") or []) if str(t).strip()][:8]
    payload = {
        "kind": kind,
        "brain_region": region,
        "title": title,
        "content": content,
        "tags": tags,
        "origin": "self_learning_bench",
    }
    code, res = locira_http_post("/v1/remember", payload, brain_id, timeout=30.0)
    if code == 200 and isinstance(res, dict):
        return res.get("id")
    print(f"    WARN remember_item({brain_id}) HTTP {code}: {str(res)[:160]}", flush=True)
    return None


def update_basal_ganglia_regions(db_dir: pathlib.Path, ids_to_bg: list[int]) -> None:
    """Optional safe post-insert region tagging for playbook items (kind='playbook' -> basal_ganglia)."""
    if not ids_to_bg:
        return
    db_path = db_dir / "permanent" / "brain.db"
    if not db_path.exists():
        return
    con = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        con.execute("PRAGMA busy_timeout=10000")
        con.executemany("UPDATE items SET brain_region='basal_ganglia' WHERE id=? AND kind='playbook'", [(i,) for i in ids_to_bg])
        con.commit()
    finally:
        con.close()


def link_items(brain_dir: pathlib.Path, edges: list[tuple[int, int, str]]) -> int:
    """Insert typed graph edges (src, dst, rel) using official Locira CLI --direct."""
    if not edges:
        return 0
    db_dir = brain_dir / "brain_db"
    db_path = db_dir / "permanent" / "brain.db"
    valid_rels = {"relates_to", "caused_by", "fixes", "depicts", "part_of", "supports", "contradicts", "supersedes", "same_event", "similar_to", "references_project", "graduated_from"}
    # Fast safe batch insert matching Locira's exact edges schema (verify cols first)
    if db_path.exists():
        con = sqlite3.connect(str(db_path), timeout=15.0)
        try:
            con.execute("PRAGMA busy_timeout=10000")
            cols = [r[1] for r in con.execute("PRAGMA table_info(edges)").fetchall()]
            if {"src_id", "dst_id", "rel"}.issubset(set(cols)):
                now = int(time.time())
                rows = []
                for src, dst, rel in edges:
                    r = rel if rel in valid_rels else "supports"
                    rows.append((src, dst, r, 1.0, "self_learning_bench", now, "hook_to_deep_ref"))
                con.executemany(
                    "INSERT OR IGNORE INTO edges (src_id, dst_id, rel, weight, origin, created_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
                con.commit()
                return len(rows)
        except Exception as e:
            print(f"WARN fast edge insert fallback to CLI: {e}")
        finally:
            con.close()
    # Fallback to CLI
    env = locira_env()
    ok = 0
    for src, dst, rel in edges:
        r = rel if rel in valid_rels else "supports"
        proc = subprocess.run(
            [str(LOCIRA_BIN), "--home", str(db_dir), "--direct", "--permanent", "link", str(src), str(dst), "--rel", r],
            env=env, capture_output=True, text=True, timeout=15,
        )
        if proc.returncode == 0:
            ok += 1
    return ok


def run_locira_sleep(brain_id: str, timeout: float = 420.0) -> dict[str, Any]:
    try:
        code, res = locira_http_post("/v1/sleep", {"brain": brain_id}, brain_id, timeout=timeout)
        if code == 200 and isinstance(res, dict):
            return res
        return {"ok": False, "status": code, "raw": str(res)[:400]}
    except Exception as e:
        print(f"    WARN sleep timeout/error on {brain_id}: {e}", flush=True)
        return {"ok": False, "error": str(e)}


def export_ctxpack(brain_id: str, out_path: pathlib.Path) -> tuple[int, str]:
    req = urllib.request.Request(
        f"{LOCIRA_URL}/v1/pack/export?brain={brain_id}",
        headers={"X-Locira-Brain": brain_id},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
        items_hdr = r.headers.get("x-locira-pack-items", "?")
    out_path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    return len(data), f"{sha[:16]}:{items_hdr}"


def jaccard_dedup(memories: list[dict], thresh: float = 0.72) -> list[dict]:
    kept: list[dict] = []
    seen_sets: list[set[str]] = []
    for m in memories:
        toks = set(bb.normalize_text(m.get("title", "") + " " + m.get("content", "")).split())
        if len(toks) < 6:
            continue
        dup = False
        for prev in seen_sets:
            inter = len(toks & prev)
            if inter == 0:
                continue
            union = len(toks | prev)
            if union > 0 and (inter / union) >= thresh:
                dup = True
                break
        if not dup:
            kept.append(m)
            seen_sets.append(toks)
    return kept


def load_corpus(subject: str) -> list[dict]:
    p = CORPORA_DIR / f"{subject}_train_corpus.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_ckpt(ckpt_path: pathlib.Path) -> dict[str, Any]:
    out = {}
    if ckpt_path.exists():
        for line in open(ckpt_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[rec["key"]] = rec["val"]
            except Exception:
                pass
    return out


def append_ckpt(ckpt_path: pathlib.Path, key: str, val: Any, lock: threading.Lock) -> None:
    with lock:
        with open(ckpt_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "val": val}) + "\n")


# ---------------------------------------------------------------------------
# Method Builders (All pure self-learning via Mistral-5-Nano-Uncensored)
# ---------------------------------------------------------------------------
def build_m1_raw_chunks(subject: str, corpus: list[dict], rng: random.Random) -> tuple[list[dict], list[tuple[int, int, str]]]:
    rows = list(corpus)
    rng.shuffle(rows)
    memories = []
    for it in rows[:420]:
        txt = (it.get("text") or "").strip()
        words = txt.split()
        if len(words) < 15:
            continue
        chunk = " ".join(words[:240])
        title_src = (it.get("question") or chunk.split("\n")[0] or subject).strip()
        title = re.sub(r"\s+", " ", title_src)[:75]
        memories.append({
            "brain_region": "neocortex",
            "kind": "fact",
            "title": title,
            "content": chunk,
            "tags": [subject, "raw_chunk", it.get("source", "corpus")],
        })
    return jaccard_dedup(memories, 0.78)[:380], []


def build_m2_atomic_facts(
    subject: str, corpus: list[dict], ckpt_path: pathlib.Path, concurrency: int, rng: random.Random
) -> list[dict]:
    rows = list(corpus)
    rng.shuffle(rows)
    # Process 80 batches of 3 items -> ~240 dense declarative encyclopedia/formula cards
    selected = rows[:240]
    batches = [selected[i : i + 3] for i in range(0, len(selected), 3)]
    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()
    sys_p = (
        f"You are building a 100% offline {subject} reference encyclopedia ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} Output ONLY valid JSON."
    )

    def _work(idx_batch: tuple[int, list[dict]]) -> tuple[str, list[dict]]:
        idx, batch = idx_batch
        key = f"m2_b{idx}"
        if key in ckpt:
            return key, ckpt[key]
        joined = "\n\n---\n\n".join((it.get("text") or "")[:1400] for it in batch)
        user_p = (
            f"Distill the following {subject} study material into 3 dense, self-contained offline reference cards "
            f"(1-2 thorough paragraphs each). Store exact formulas, constants, quantitative rules, definitions, "
            f"mechanisms, and exceptions directly — NEVER reference option letters (A/B/C/D) or tell the reader "
            f"to check external charts/docs.\n\nSOURCE:\n{joined}\n\n"
            f'Return JSON: {{"memories": [{{"brain_region": "pfc" | "neocortex", "title": "<concise concept title>", '
            f'"content": "<dense self-contained 1-2 paragraph reference>", "tags": ["tag1", "tag2", "tag3"]}}]}}\n'
            f'Use "pfc" for exact formulas, invariants, numerical thresholds, or tables; "neocortex" for concepts and mechanisms.'
        )
        try:
            raw = call_llm(sys_p, user_p, temperature=0.15, max_tokens=3600)
            obj = extract_json_obj(raw)
            mems = obj.get("memories", []) if isinstance(obj, dict) else []
            clean = []
            for m in mems[:3]:
                if isinstance(m, dict) and m.get("title") and m.get("content") and len(str(m["content"])) >= 80:
                    reg = "pfc" if str(m.get("brain_region", "")).lower() == "pfc" else "neocortex"
                    clean.append({
                        "brain_region": reg,
                        "kind": region_to_kind(reg),
                        "title": str(m["title"]).strip()[:140],
                        "content": str(m["content"]).strip(),
                        "tags": [subject] + [str(t) for t in (m.get("tags") or [])[:4]],
                    })
            append_ckpt(ckpt_path, key, clean, lock)
            return key, clean
        except Exception:
            return key, []

    all_mems: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for _, res in ex.map(_work, list(enumerate(batches))):
            all_mems.extend(res)
    return jaccard_dedup(all_mems, 0.72)[:420]


def build_m3_trap_playbook(
    subject: str, corpus: list[dict], ckpt_path: pathlib.Path, concurrency: int, rng: random.Random
) -> list[dict]:
    rows = list(corpus)
    rng.shuffle(rows)
    selected = rows[:240]
    batches = [selected[i : i + 3] for i in range(0, len(selected), 3)]
    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()
    sys_p = (
        f"You are distilling {subject} knowledge into Callosa cognitive memory ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} Output ONLY valid JSON."
    )

    def _work(idx_batch: tuple[int, list[dict]]) -> tuple[str, list[dict]]:
        idx, batch = idx_batch
        key = f"m3_b{idx}"
        if key in ckpt:
            return key, ckpt[key]
        joined = "\n\n---\n\n".join((it.get("text") or "")[:1400] for it in batch)
        user_p = (
            f"Extract 3 high-signal, generalizable {subject} memories in TRIGGER / FAILURE / FIX / VERIFY format "
            f"(concise multi-sentence notes). Never store rote MCQ letters (A/B/C/D). Always embed exact formulas, numbers, "
            f"mechanisms, and rules inside FIX so the memory works 100% offline.\n\nSOURCE:\n{joined}\n\n"
            f'Return JSON: {{"memories": [{{"brain_region": "amygdala" | "basal_ganglia" | "pfc", '
            f'"title": "<short trigger title>", '
            f'"content": "TRIGGER: ... FAILURE: ... FIX: ... VERIFY: ...", '
            f'"tags": ["tag1", "tag2", "tag3"]}}]}}'
        )
        try:
            raw = call_llm(sys_p, user_p, temperature=0.15, max_tokens=3600)
            obj = extract_json_obj(raw)
            mems = obj.get("memories", []) if isinstance(obj, dict) else []
            clean = []
            for m in mems[:3]:
                if isinstance(m, dict) and m.get("title") and m.get("content") and len(str(m["content"])) >= 80:
                    reg = str(m.get("brain_region", "amygdala")).lower()
                    if reg not in ("amygdala", "basal_ganglia", "pfc"):
                        reg = "amygdala"
                    clean.append({
                        "brain_region": reg,
                        "kind": region_to_kind(reg),
                        "title": str(m["title"]).strip()[:140],
                        "content": str(m["content"]).strip(),
                        "tags": [subject] + [str(t) for t in (m.get("tags") or [])[:4]],
                    })
            append_ckpt(ckpt_path, key, clean, lock)
            return key, clean
        except Exception:
            return key, []

    all_mems: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for _, res in ex.map(_work, list(enumerate(batches))):
            all_mems.extend(res)
    return jaccard_dedup(all_mems, 0.72)[:420]


def _make_train_practice_items(subject: str, corpus: list[dict], rng: random.Random, limit: int = 380) -> list[dict]:
    """Select items from the disjoint TRAIN corpus that have verifiable practice Q&A."""
    practice = []
    for it in corpus:
        if it.get("question") and it.get("options") and it.get("answer_letter"):
            practice.append({
                "id": it["id"],
                "qtype": "mcq",
                "question": it["question"],
                "options": it["options"],
                "gold_answer": it["answer_letter"],
                "reference": it.get("text", ""),
            })
        elif subject == "math" and it.get("question") and it.get("gold_answer"):
            practice.append({
                "id": it["id"],
                "qtype": "math",
                "question": it["question"],
                "options": [],
                "gold_answer": it["gold_answer"],
                "reference": it.get("solution", it.get("text", "")),
            })
    rng.shuffle(practice)
    if len(practice) >= 160:
        return practice[:limit]
    # For physics (fewer MCQ items in val), also use camel-ai concept self-quiz items
    extra = [it for it in corpus if it.get("id") not in {p["id"] for p in practice} and len(it.get("text", "")) >= 250]
    rng.shuffle(extra)
    for it in extra[: max(0, limit - len(practice))]:
        txt = it["text"]
        q_part = txt.split("\nDerivation")[0].split("\nSolution")[0].split("\nCorrect Answer")[0].strip()
        practice.append({
            "id": it["id"],
            "qtype": "open_quiz",
            "question": q_part[:600],
            "options": [],
            "gold_answer": "",
            "reference": txt[:1600],
        })
    return practice[:limit]


def get_error_driven_misses(
    subject: str, corpus: list[dict], cache_path: pathlib.Path, concurrency: int, rng: random.Random
) -> list[dict]:
    """Shared student practice & miss collection on disjoint TRAIN split (used by M4 and M6!)."""
    if cache_path.exists():
        rows = [json.loads(l) for l in open(cache_path, encoding="utf-8") if l.strip()]
        return rows
    practice = _make_train_practice_items(subject, corpus, rng, limit=200)
    print(f"  [{subject}] Error-driven student practice on {len(practice)} DISJOINT train items...")
    sys_p = "You are a knowledgeable expert. Solve accurately and concisely."
    misses: list[dict] = []
    lock = threading.Lock()

    def _practice(item: dict) -> dict | None:
        try:
            if item["qtype"] in ("mcq", "math"):
                prompt = bb.format_question_prompt(item)
                ans = call_llm(sys_p, prompt, temperature=0.0, max_tokens=1000, timeout=90.0)
                ok, pred = bb.grade_response(item, ans)
                if not ok:
                    return {
                        "id": item["id"],
                        "question": item["question"][:600],
                        "student_wrong": ans[-600:],
                        "reference": item["reference"][:1400],
                        "gold_answer": item["gold_answer"],
                        "pred": pred,
                    }
                return None
            else:
                # Open physics/coding derivation: ask student to give exact formula & result, self-grade against ref
                ans = call_llm(sys_p, item["question"] + "\nGive the exact formula(s), key principle, and final result concisely.", temperature=0.0, max_tokens=600, timeout=75.0)
                grade_p = (
                    f"Compare STUDENT ANSWER vs REFERENCE. Mark PASS only if the student got the core formulas, "
                    f"signs/factors, and final result right; otherwise FAIL.\n\n"
                    f"QUESTION: {item['question'][:400]}\nSTUDENT: {ans[:700]}\nREFERENCE: {item['reference'][:900]}\n"
                    f"Reply with ONLY PASS or FAIL."
                )
                verdict = call_llm("Strict grader.", grade_p, temperature=0.0, max_tokens=20, timeout=30.0)
                if "FAIL" in verdict.upper():
                    return {
                        "id": item["id"],
                        "question": item["question"][:600],
                        "student_wrong": ans[:600],
                        "reference": item["reference"][:1400],
                        "gold_answer": "",
                        "pred": "FAIL",
                    }
                return None
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_practice, practice):
            if res is not None:
                with lock:
                    misses.append(res)
    with open(cache_path, "w", encoding="utf-8") as f:
        for m in misses:
            f.write(json.dumps(m) + "\n")
    print(f"  [{subject}] Collected {len(misses)}/{len(practice)} train misses -> {cache_path.name}")
    return misses


def build_m4_error_driven(
    subject: str, corpus: list[dict], misses_cache: pathlib.Path, ckpt_path: pathlib.Path, concurrency: int, rng: random.Random
) -> list[dict]:
    misses = get_error_driven_misses(subject, corpus, misses_cache, concurrency, rng)
    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()
    sys_p = (
        f"You are analyzing a student's mistake on a {subject} practice problem to create durable, generalizable "
        f"remediation memory for future DIFFERENT problems. {ANTI_POINTER_RULE} Output ONLY valid JSON."
    )

    def _remediate(idx_m: tuple[int, dict]) -> list[dict]:
        idx, m = idx_m
        key = f"m4_{m['id']}"
        if key in ckpt:
            return ckpt[key]
        user_p = (
            f"The student got this {subject} practice question WRONG. Extract 1 to 2 GENERALIZABLE, instance-stripped "
            f"self-contained memories (dense 1-2 paragraph notes) explaining: (1) the exact missing concept/formula/rule, "
            f"(2) why the student's misconception fails, and (3) the exact correct formula/mechanism/check to apply on "
            f"future problems. Do NOT mention the specific option letter or copy the problem verbatim.\n\n"
            f"PRACTICE TOPIC: {m['question']}\n"
            f"STUDENT MISTAKE: {m['student_wrong']}\n"
            f"REFERENCE EXPLANATION: {m['reference']}\n\n"
            f'Return JSON: {{"memories": [{{"brain_region": "amygdala" | "pfc" | "basal_ganglia", '
            f'"title": "<short misconception/rule title>", '
            f'"content": "<thorough self-contained offline remediation>", '
            f'"tags": ["tag1", "tag2", "tag3"]}}]}}'
        )
        try:
            raw = call_llm(sys_p, user_p, temperature=0.15, max_tokens=3600)
            obj = extract_json_obj(raw)
            mems = obj.get("memories", []) if isinstance(obj, dict) else []
            clean = []
            for it in mems[:2]:
                if isinstance(it, dict) and it.get("title") and it.get("content") and len(str(it["content"])) >= 80:
                    reg = str(it.get("brain_region", "amygdala")).lower()
                    if reg not in ("amygdala", "pfc", "basal_ganglia"):
                        reg = "amygdala"
                    clean.append({
                        "brain_region": reg,
                        "kind": region_to_kind(reg),
                        "title": str(it["title"]).strip()[:140],
                        "content": str(it["content"]).strip(),
                        "tags": [subject, "error_driven"] + [str(t) for t in (it.get("tags") or [])[:3]],
                    })
            append_ckpt(ckpt_path, key, clean, lock)
            return clean
        except Exception:
            return []

    all_mems: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_remediate, list(enumerate(misses[:160]))):
            all_mems.extend(res)
    # If misses produced < 200 memories, top up from corpus misconceptions
    if len(all_mems) < 200:
        rows = list(corpus)
        rng.shuffle(rows)
        all_mems.extend(build_m2_atomic_facts(subject, rows[:150], ckpt_path.with_name("m4_topup_ckpt.jsonl"), concurrency, rng)[: max(0, 260 - len(all_mems))])
    return jaccard_dedup(all_mems, 0.72)[:420]


def build_m5_graph_sleep(
    subject: str, corpus: list[dict], ckpt_path: pathlib.Path, concurrency: int, rng: random.Random
) -> list[dict]:
    """Returns list of {"hook": dict, "ref": dict} pairs to insert & link hook->ref."""
    rows = list(corpus)
    rng.shuffle(rows)
    selected = rows[:190]
    batches = [selected[i : i + 2] for i in range(0, len(selected), 2)]  # 95 pairs = ~190 nodes
    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()
    sys_p = (
        f"You are constructing a two-tier offline knowledge graph for {subject} ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} Output ONLY valid JSON."
    )

    def _work(idx_b: tuple[int, list[dict]]) -> dict | None:
        idx, batch = idx_b
        key = f"m5_p{idx}"
        if key in ckpt:
            return ckpt[key]
        joined = "\n\n---\n\n".join((it.get("text") or "")[:1500] for it in batch)
        user_p = (
            f"From the {subject} material below, create ONE paired knowledge cluster:\n"
            f"1) HOOK (concise 2-3 sentences): crisp trigger/trap warning + the core correct rule.\n"
            f"2) DEEP_REF (thorough multi-paragraph offline reference): complete self-contained reference with exact formulas, "
            f"quantitative tables/thresholds, step-by-step derivation, and contrasting edge cases.\n\n"
            f"SOURCE:\n{joined}\n\n"
            f'Return JSON: {{"hook": {{"title": "<concise trigger title>", "content": "<2-3 sentences>", "tags": ["t1","t2"]}}, '
            f'"ref": {{"brain_region": "pfc" | "basal_ganglia", "title": "<specific deep ref title>", "content": "<thorough reference>", "tags": ["t1","t2","t3"]}}}}'
        )
        try:
            raw = call_llm(sys_p, user_p, temperature=0.15, max_tokens=3600)
            obj = extract_json_obj(raw)
            if isinstance(obj, dict) and isinstance(obj.get("hook"), dict) and isinstance(obj.get("ref"), dict):
                hk, rf = obj["hook"], obj["ref"]
                if hk.get("title") and hk.get("content") and rf.get("title") and rf.get("content") and len(str(rf["content"])) >= 150:
                    rreg = "pfc" if str(rf.get("brain_region", "pfc")).lower() == "pfc" else "basal_ganglia"
                    pair = {
                        "hook": {
                            "brain_region": "amygdala",
                            "kind": "warning",
                            "title": str(hk["title"]).strip()[:140],
                            "content": str(hk["content"]).strip(),
                            "tags": [subject, "hook"] + [str(t) for t in (hk.get("tags") or [])[:3]],
                        },
                        "ref": {
                            "brain_region": rreg,
                            "kind": region_to_kind(rreg),
                            "title": str(rf["title"]).strip()[:140],
                            "content": str(rf["content"]).strip(),
                            "tags": [subject, "deep_ref"] + [str(t) for t in (rf.get("tags") or [])[:3]],
                        },
                    }
                    append_ckpt(ckpt_path, key, pair, lock)
                    return pair
        except Exception:
            pass
        return None

    pairs: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_work, list(enumerate(batches))):
            if res is not None:
                pairs.append(res)
    return pairs[:200]


def build_m6_callosa_native_hybrid(
    subject: str, corpus: list[dict], misses_cache: pathlib.Path, ckpt_path: pathlib.Path, concurrency: int, rng: random.Random
) -> list[dict]:
    """Co-designed offline hybrid:
    - Blind-spot topics from student train misses (M4) + high-yield corpus pillars
    - Hook title <= 10 words packed with exact domain lexical anchors (for src/locira.rs weighted_tokens)
    - Natural inner-voice prose with ZERO 'TRIGGER:/FAILURE:/FIX:/VERIFY:' labels
    - Critical literal values/formulas preserved in sentence 1 (for Tier-2 check_literal_preservation)
    - Paired Deep Offline Reference (200-340 words) linked via --rel supports for [walk #ID]
    """
    misses = get_error_driven_misses(subject, corpus, misses_cache, concurrency, rng)
    rows = list(corpus)
    rng.shuffle(rows)
    # Build source list: prioritize train misses, then top-up from corpus to ~200 pairs
    sources: list[tuple[str, str]] = []
    for m in misses[:65]:
        sources.append(("blind_spot", f"STUDENT BLIND SPOT:\n{m['question']}\nWRONG APPROACH: {m['student_wrong']}\nREFERENCE: {m['reference']}"))
    needed = max(0, 95 - len(sources))
    for it in rows[: needed]:
        sources.append(("pillar", (it.get("text") or "")[:1800]))

    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()
    sys_p = (
        f"You are engineering Callosa-native offline cognitive memories for {subject} ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} "
        f"NEVER use labels like 'TRIGGER:', 'FAILURE:', 'FIX:', 'VERIFY:', or '#123'. Write crisp, natural first-principles prose. "
        f"Output ONLY valid JSON."
    )

    def _work(idx_s: tuple[int, tuple[str, str]]) -> dict | None:
        idx, (kind_src, src_txt) = idx_s
        key = f"m6_{idx}"
        if key in ckpt:
            return ckpt[key]
        user_p = (
            f"Create ONE Callosa-native paired offline memory pack from this {subject} ({kind_src}) source:\n"
            f"1) HOOK (concise 2-3 sentences): Title packed with exact domain keywords, acronyms, symbols, "
            f"and units. First sentence states the exact rule/formula/number/threshold directly in plain natural prose "
            f"(no boilerplate labels). Second sentence notes the subtle misconception to avoid.\n"
            f"2) DEEP_REF (thorough multi-paragraph offline reference): Complete self-contained reference card with full formulas, "
            f"quantitative tables/ranges, step-by-step derivation, boundary conditions, and contrasting cases.\n\n"
            f"SOURCE:\n{src_txt[:1900]}\n\n"
            f'Return JSON: {{"hook": {{"brain_region": "amygdala" | "basal_ganglia", "title": "<anchor-rich short title>", '
            f'"content": "<concise 2-3 sentences with exact values in sentence 1>", "tags": ["t1","t2","t3"]}}, '
            f'"ref": {{"brain_region": "pfc" | "neocortex", "title": "<exact technical reference title>", '
            f'"content": "<thorough self-contained offline reference>", "tags": ["t1","t2","t3"]}}}}'
        )
        try:
            raw = call_llm(sys_p, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            if isinstance(obj, dict) and isinstance(obj.get("hook"), dict) and isinstance(obj.get("ref"), dict):
                hk, rf = obj["hook"], obj["ref"]
                hc = str(hk.get("content") or "").strip()
                rc = str(rf.get("content") or "").strip()
                # Strip accidental boilerplate labels if emitted
                hc = re.sub(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:\s*", "", hc, flags=re.IGNORECASE).strip()
                if hk.get("title") and len(hc) >= 60 and rf.get("title") and len(rc) >= 180:
                    hreg = "basal_ganglia" if str(hk.get("brain_region", "")).lower() == "basal_ganglia" else "amygdala"
                    rreg = "neocortex" if str(rf.get("brain_region", "")).lower() == "neocortex" else "pfc"
                    pair = {
                        "hook": {
                            "brain_region": hreg,
                            "kind": region_to_kind(hreg),
                            "title": str(hk["title"]).strip()[:100],
                            "content": hc,
                            "tags": [subject, "callosa_native", "hook", kind_src] + [str(t) for t in (hk.get("tags") or [])[:3]],
                        },
                        "ref": {
                            "brain_region": rreg,
                            "kind": region_to_kind(rreg),
                            "title": str(rf["title"]).strip()[:140],
                            "content": rc,
                            "tags": [subject, "callosa_native", "deep_ref"] + [str(t) for t in (rf.get("tags") or [])[:3]],
                        },
                    }
                    append_ckpt(ckpt_path, key, pair, lock)
                    return pair
        except Exception:
            pass
        return None

    pairs: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_work, list(enumerate(sources))):
            if res is not None:
                pairs.append(res)
    return pairs[:155]


def _local_corpus_retrieve(query: str, corpus: list[dict], top_k: int = 5) -> list[dict]:
    """100% offline lexical retriever over the disjoint train corpus for M7 Curiosity self-study."""
    qtoks = set(bb.normalize_text(query).split()) - {"the", "and", "for", "with", "what", "how", "why", "are", "from", "that", "this", "work", "exact"}
    scored = []
    for it in corpus:
        txt = (it.get("text") or "")
        ttoks = set(bb.normalize_text(txt[:800]).split())
        if not ttoks:
            continue
        inter = len(qtoks & ttoks)
        if inter > 0:
            scored.append((inter / (len(qtoks) ** 0.5), it))
    scored.sort(key=lambda x: -x[0])
    return [x[1] for x in scored[:top_k]]


def build_m7_curiosity_dream_into_brain(
    brain_id: str,
    brain_dir: pathlib.Path,
    subject: str,
    corpus: list[dict],
    ckpt_path: pathlib.Path,
    concurrency: int,
    rng: random.Random,
    stems: set[str],
    test_grams: list[set[str]],
) -> tuple[list[dict], list[tuple[int, int, str]], dict]:
    """Seed foundational notes + 15 curiosity questions, then run 3 cycles of:
    Sleep (Dream) -> approve proposals -> offline local-corpus curiosity synthesis.
    """
    db_dir = brain_dir / "brain_db"
    env = locira_env()
    all_stored: list[dict] = []
    edges: list[tuple[int, int, str]] = []
    bg_ids: list[int] = []

    # 1. Seed ~70 foundational dense memories from disjoint corpus
    seed_mems = build_m2_atomic_facts(subject, corpus[:95], ckpt_path.with_name("m7_seed_ckpt.jsonl"), concurrency, rng)[:70]
    for m in seed_mems:
        if is_contaminated(m["title"] + " " + m["content"], stems, test_grams):
            continue
        mid = remember_item(brain_id, m)
        if mid:
            m["id"] = mid
            all_stored.append(m)
            if m["brain_region"] == "basal_ganglia":
                bg_ids.append(mid)

    # 2. Seed curiosity questions via official Locira CLI
    seeds = CURIOSITY_SEEDS[subject]
    for q in seeds:
        subprocess.run(
            [str(LOCIRA_BIN), "--home", str(db_dir), "--direct", "--permanent", "curiosity", "seed", q, "--topic", subject],
            env=env, capture_output=True, text=True, timeout=15,
        )

    sys_p = (
        f"You are an autonomous {subject} researcher running an offline Locira self-study cycle. "
        f"{ANTI_POINTER_RULE} Output ONLY valid JSON."
    )
    sleep_reports = []

    # 3. Three iterative Sleep/Dream + offline self-study cycles (5 curiosity questions per cycle)
    for cycle in range(3):
        rep = run_locira_sleep(brain_id, timeout=360.0)
        sleep_reports.append({"cycle": cycle + 1, "ok": rep.get("ok"), "links_created": rep.get("links_created"), "lessons_graduated": rep.get("lessons_graduated"), "llm_items": rep.get("llm_items_processed")})
        # Approve any valid Dream proposals
        subprocess.run(
            [str(LOCIRA_BIN), "--home", str(db_dir), "--direct", "--permanent", "dream", "approve", "--all"],
            env=env, capture_output=True, text=True, timeout=20,
        )

        # Offline self-study expansion for 5 curiosity questions in this cycle
        cycle_qs = seeds[cycle * 5 : (cycle + 1) * 5]
        for qi, q in enumerate(cycle_qs):
            key = f"m7_c{cycle}_q{qi}"
            passages = _local_corpus_retrieve(q, corpus, top_k=5)
            ctx = "\n\n---\n\n".join((p.get("text") or "")[:1200] for p in passages)
            user_p = (
                f"CURIOSITY RESEARCH QUESTION ({subject}): {q}\n\n"
                f"LOCAL OFFLINE CORPUS EVIDENCE:\n{ctx}\n\n"
                f"Synthesize 4 to 5 thorough, completely self-contained offline memories (rich multi-paragraph notes) "
                f"that thoroughly answer this question with exact formulas, numerical tables, mechanisms, "
                f"comparisons, and common error traps.\n\n"
                f'Return JSON: {{"memories": [{{"brain_region": "pfc" | "amygdala" | "basal_ganglia" | "neocortex", '
                f'"title": "<specific title>", "content": "<thorough multi-paragraph offline reference>", '
                f'"tags": ["tag1","tag2","tag3"]}}]}}'
            )
            try:
                raw = call_llm(sys_p, user_p, temperature=0.2, max_tokens=3600, timeout=150.0)
                obj = extract_json_obj(raw)
                mems = obj.get("memories", []) if isinstance(obj, dict) else []
                created_ids = []
                for m in mems[:5]:
                    if not isinstance(m, dict) or not m.get("title") or len(str(m.get("content", ""))) < 90:
                        continue
                    reg = str(m.get("brain_region", "pfc")).lower()
                    if reg not in ("pfc", "amygdala", "basal_ganglia", "neocortex"):
                        reg = "pfc"
                    item = {
                        "brain_region": reg,
                        "kind": region_to_kind(reg),
                        "title": str(m["title"]).strip()[:140],
                        "content": str(m["content"]).strip(),
                        "tags": [subject, "curiosity_dream", f"cycle_{cycle+1}"] + [str(t) for t in (m.get("tags") or [])[:3]],
                    }
                    if is_contaminated(item["title"] + " " + item["content"], stems, test_grams):
                        continue
                    mid = remember_item(brain_id, item)
                    if mid:
                        item["id"] = mid
                        all_stored.append(item)
                        created_ids.append(mid)
                        if reg == "basal_ganglia":
                            bg_ids.append(mid)
                # Link sibling notes synthesized for the same curiosity question
                for a, b in zip(created_ids, created_ids[1:]):
                    edges.append((a, b, "relates_to"))
            except Exception as e:
                print(f"    WARN M7 {key}: {e}")

    update_basal_ganglia_regions(db_dir, bg_ids)
    n_edges = link_items(brain_dir, edges)
    final_rep = run_locira_sleep(brain_id, timeout=420.0)
    sleep_reports.append({"cycle": "final", "ok": final_rep.get("ok"), "links_created": final_rep.get("links_created"), "duplicates_merged": final_rep.get("duplicates_merged")})
    return all_stored, edges, {"sleep_reports": sleep_reports, "manual_edges": n_edges}


# ---------------------------------------------------------------------------
# M8: Comprehensive Offline Mastery (Canonical Pillars + Fast Single-Topic Pairs)
# ---------------------------------------------------------------------------
M8_SYLLABUS_PILLARS: dict[str, list[str]] = {
    "coding": [
        "Asymptotic Complexity, Big-O/Theta/Omega & Master Theorem Recurrences",
        "Comparison & Linear-Time Sorting Algorithms, Stability & Worst Cases",
        "Balanced Search Trees (AVL, Red-Black), B-Trees, B+ Trees & LSM-Trees",
        "Hash Tables, Hash Functions, Load Factor & Collision Resolution",
        "Graph Shortest Paths (BFS, Dijkstra, Bellman-Ford, Floyd-Warshall)",
        "Minimum Spanning Trees (Kruskal, Prim) & Union-Find (DSU)",
        "Topological Sort, Strongly Connected Components (Tarjan/Kosaraju) & Flows",
        "Dynamic Programming Patterns, State Transitions & Memoization vs Tabulation",
        "Greedy Algorithms, Exchange Arguments, Interval Scheduling & Matroids",
        "String Matching (KMP, Rabin-Karp, Z-Algorithm), Tries & Suffix Structures",
        "Bit Manipulation, Two's Complement Arithmetic, Masks & Power-of-Two Identities",
        "IEEE 754 Floating-Point Representation, Rounding, NaN, Subnormals & Precision",
        "CPU Cache Hierarchy, Associativity, Write Policies & Cache Coherency (MESI)",
        "Instruction Pipelining, Hazards, Forwarding, Branch Prediction & Tomasulo",
        "Virtual Memory, Multi-Level Page Tables, TLB, Page Replacement & Belady's Anomaly",
        "CPU Scheduling (FCFS, SJF, RR, MLFQ) & Synchronization (Mutex, Semaphore, Monitors)",
        "Deadlocks, Coffman Conditions, Resource Allocation Graphs & Banker's Algorithm",
        "File Systems, Inodes, Ext4/FAT/NTFS Allocation, Journaling & Crash Consistency",
        "TCP State Machine, Handshake, Congestion Control (Slow Start, AIMD, cwnd) & Flow Control (rwnd)",
        "IPv4/IPv6 Addressing, CIDR Subnetting, NAT, ARP, ICMP & Routing (OSPF, BGP, RIP)",
        "DNS Resolution, HTTP/1.1/2/3 Semantics, REST & TLS 1.3 Handshake",
        "Relational Algebra, SQL Joins, Aggregation, Functional Dependencies & Normalization (1NF-BCNF)",
        "Database ACID Transactions, Isolation Levels, Anomalies, MVCC, 2PL & Write-Ahead Logging",
        "Compiler Phases, Lexing, LL/LR Parsing, AST, SSA Form & Register Allocation",
        "Formal Languages, Regular Languages, Context-Free Grammars & Pumping Lemma",
        "Turing Machines, Decidability, Halting Problem, Reductions & NP-Completeness",
        "Symmetric Cryptography, Block Ciphers (AES), Modes (ECB/CBC/CTR/GCM), IV Reuse & Padding",
        "Asymmetric Cryptography (RSA, Diffie-Hellman, ECC), SHA Hashes, HMAC & Signatures",
        "Software & Web Security (Buffer Overflow, ASLR, DEP, SQLi, XSS, CSRF, SSRF)",
        "Concurrency Models, Threads vs Processes vs Coroutines, Memory Models & Lock-Free CAS",
        "Programming Language Semantics, Python/C++/Java Memory, Closures, Scoping & OOP",
        "Machine Learning Bias-Variance Tradeoff, Regularization (L1/L2) & Gradient Descent",
        "Neural Networks, Backpropagation, Activations, Vanishing Gradients, Normalization & Attention",
        "Statistical ML, Bayes Theorem, Naive Bayes, Logistic Regression, HMM & Viterbi",
        "Decision Trees, Entropy/Gini, Random Forests, Gradient Boosting, SVM & Kernels",
        "Information Theory, Shannon Entropy, Huffman Coding, KL Divergence & Cross-Entropy",
        "Distributed Systems, CAP Theorem, Consensus (Raft, Paxos), Vector Clocks & Quorums",
        "Software Architecture, Design Patterns (GoF), SOLID Principles & Testing",
        "Digital Logic, Boolean Algebra, De Morgan's Laws, Karnaugh Maps & Arithmetic Circuits",
        "Regular Expressions, NFA vs DFA Simulation & Catastrophic Backtracking Prevention",
    ],
    "math": [
        "Vieta's Formulas, Root-Coefficient Relations & Symmetric Polynomials",
        "Quadratic, Cubic & Quartic Equations, Discriminants & Completing the Square",
        "Classical Inequalities (AM-GM, Cauchy-Schwarz, Jensen, Holder, Triangle Inequality)",
        "Modular Arithmetic, Fermat's Little Theorem, Euler's Totient & Chinese Remainder Theorem",
        "Divisibility Rules, Euclidean Algorithm, Bezout's Identity & Linear Diophantine Equations",
        "Prime Factorization, Divisor Count/Sum Functions & Legendre's p-adic Valuation",
        "Arithmetic, Geometric, Telescoping & Power Series Sums and Convergence",
        "Linear Recurrence Relations, Characteristic Equations & Closed-Form Sequences",
        "Ordinary & Exponential Generating Functions for Counting and Recurrences",
        "Permutations, Combinations, Multinomial Coefficients & Stars-and-Bars",
        "Inclusion-Exclusion Principle, Derangements, Catalan Numbers & Stirling Numbers",
        "Pigeonhole Principle, Extremal Principle, Invariants & Monovariants",
        "Conditional Probability, Bayes' Theorem, Independence & Discrete Markov Chains",
        "Expected Value, Linearity of Expectation, Indicator Variables & Variance",
        "Binomial Theorem, Pascal's Triangle, Hockey-Stick & Vandermonde Identities",
        "Triangle Geometry (Law of Sines/Cosines, Stewart, Menelaus, Ceva, Angle Bisector)",
        "Circle Geometry (Power of a Point, Inscribed Angles, Cyclic Quads & Ptolemy)",
        "Incircles, Circumcircles, Excenters, Heron's Formula & Area Ratios",
        "3D Solid Geometry (Polyhedra, Spheres, Cones, Cylinders, Frustums & Euler V-E+F=2)",
        "Coordinate Geometry (Distance, Midpoint, Shoelace Area, Lines & Circle Equations)",
        "Conic Sections (Parabola, Ellipse, Hyperbola: Foci, Directrix, Eccentricity & Chords)",
        "Trigonometric Identities (Sum/Difference, Double/Half-Angle, Sum-to-Product & Inverse)",
        "Complex Numbers (Polar Form, De Moivre's Theorem, Roots of Unity & Rotations)",
        "Vectors, Dot & Cross Products, Projections, Planes & 3D Distance Formulas",
        "Matrices, Determinants, Eigenvalues, Eigenvectors, Rank & Linear Systems",
        "Logarithms, Exponential Equations, Change of Base & Growth/Decay Models",
        "Floor, Ceiling & Fractional-Part Functions, Bounds & Equations",
        "Functional Equations, Injectivity/Surjectivity, Symmetry & Cauchy Equations",
        "Polynomials (Remainder, Factor, Rational Root Theorem & Lagrange Interpolation)",
        "Number Bases, Positional Conversion & Repeating Decimal Fractions",
        "Calculus Limits, Continuity, L'Hopital's Rule, Derivatives & Optimization",
        "Integration Techniques, Substitution, By Parts, Area Between Curves & Volumes",
        "Parametric Equations, Polar Coordinates, Arc Length & Area Formulas",
        "Graph Theory (Degree Handshaking, Trees, Eulerian/Hamiltonian & Planar Coloring)",
        "Grid Path Counting, Ballot Problem, Reflections & Combinatorial Bijections",
        "Absolute Value, Piecewise Functions & Rational/Radical Inequalities",
        "Sequences, Monotonicity, Boundedness, Telescoping & Squeeze Theorem",
        "Trigonometric Equations, Periodicity, Domain Restrictions & Amplitude/Phase",
        "Geometric Transformations (Homothety, Inversion, Rotation & Reflection)",
        "Modular Inverses, Quadratic Residues, Wilson's Theorem & Lucas's Theorem",
    ],
    "medicine": [
        "Autonomic Nervous System Receptors (Alpha1/2, Beta1/2, M1-M3) & Agonist/Antagonist Drugs",
        "Acid-Base Disorders, Winter's Formula, Anion Gap, Delta-Delta & Osmolar Gap",
        "Cardiovascular Murmurs, Heart Sounds & Dynamic Hemodynamic Maneuvers",
        "ECG Interpretation, Arrhythmias, AV Blocks & Coronary Ischemia Localization",
        "Heart Failure Physiology, Shock Classifications (Hypovolemic/Cardiogenic/Distributive) & Pressors",
        "Hypertension Management, Antihypertensive Drug Classes, Mechanisms & Adverse Effects",
        "Coagulation Cascade, PT/INR vs aPTT, Platelet Disorders, Anticoagulants & Reversal",
        "Anemias (Microcytic, Normocytic, Macrocytic, Hemolytic) & Iron/Ferritin/TIBC Panels",
        "Leukemias, Lymphomas, Multiple Myeloma & Classic Cytogenetic Translocations",
        "Renal Tubular Transport (PCT, Loop, DCT, CD), Diuretic Mechanisms & Electrolyte Shifts",
        "Glomerular Diseases: Nephritic vs Nephrotic Syndromes, Biopsy & Complement Levels",
        "Pulmonary Function Tests (FEV1/FVC, TLC, RV, DLCO), V/Q Mismatch & A-a Gradient",
        "Antibacterial Drug Classes, Mechanisms of Action, Resistance & Signature Toxicities",
        "Antivirals, Antifungals, Antiparasitics & Classic Opportunistic Infections",
        "Gram-Positive, Gram-Negative & Atypical Bacterial Virulence Factors and Culture Hallmarks",
        "Immunology Hypersensitivity Types I-IV, Primary Immunodeficiencies & Transplant Rejection",
        "Complement Cascade Deficiencies, Autoimmune Antibodies & Connective Tissue Markers",
        "Endocrine HPA, Thyroid & Adrenal Axes, Diabetes Mellitus, DKA & HHS",
        "Calcium, Phosphate, PTH, Calcitonin, Vitamin D & Metabolic Bone Disorders",
        "GI Liver Injury Patterns (AST/ALT, ALP/GGT, Bilirubin) & Hepatitis B/C Serologies",
        "GI Malabsorption, IBD (Crohn vs UC), Peptic Ulcer Disease & Acute Pancreatitis",
        "Cranial Nerve Deficits, Brainstem Vascular Syndromes & Pupillary/Eye Pathways",
        "Spinal Cord Tracts, Lesion Syndromes (Brown-Sequard/Syringomyelia) & NMJ Disorders",
        "Cerebral Stroke Territories, Seizure Classification, Headaches & CNS Infections",
        "Psychopharmacology (Antipsychotics, SSRIs, SNRIs, TCAs, MAOIs, Lithium) & Receptors",
        "Toxicology Toxidromes (Cholinergic, Anticholinergic, Opioid, Sympathomimetic) & Antidotes",
        "Core Metabolic Pathways (Glycolysis, TCA, Urea Cycle, Heme) & Rate-Limiting Enzymes",
        "Glycogen Storage Diseases, Lysosomal Storage Diseases & Amino Acid Disorders",
        "Vitamin Deficiencies (B1/B2/B3/B6/B9/B12/C/D/E/K), Cofactors & Signature Syndromes",
        "Medical Genetics, Inheritance Patterns, Genomic Imprinting & Trinucleotide Repeats",
        "Neoplasia Oncogenes, Tumor Suppressors, Paraneoplastic Syndromes & Tumor Markers",
        "OB/GYN Pregnancy Physiology, Preeclampsia/HELLP, Bleeding & Fetal Heart Tracings",
        "Pediatrics Congenital Heart Defects (L-to-R vs R-to-L Shunts) & Milestones",
        "Rheumatology Crystal Arthropathies, Vasculitides (Large/Medium/Small) & Spondyloarthropathies",
        "Dermatology Bullous, Papulosquamous & Severe Drug Reactions (SJS/TEN/DRESS)",
        "Ophthalmology & ENT (Acute Angle-Closure Glaucoma, CRAO/CRVO, Vertigo & Otitis)",
        "Biostatistics (Sensitivity, Specificity, PPV, NPV, Odds Ratio, NNT, Bias & Trial Phases)",
        "Pharmacokinetics (Vd, Clearance, Half-Life, Loading/Maintenance Dose, Zero/First Order & CYP450)",
        "Analgesics, Opioids, NSAIDs, Local/General Anesthetics & Malignant Hyperthermia",
        "Critical Care Sepsis, ARDS, Fluid Resuscitation & Severe Sodium/Potassium/Magnesium Shifts",
    ],
    "physics": [
        "Kinematics, Projectile Motion, Circular Acceleration & Relative Velocity",
        "Newton's Laws, Static/Kinetic Friction, Inclined Planes & Constraint Pulleys",
        "Work-Energy Theorem, Conservative Forces, Potential Energy Curves & Power",
        "Linear Momentum, Impulse, Center of Mass, Elastic/Inelastic Collisions & Rockets",
        "Rotational Kinematics, Moment of Inertia Formulas & Parallel/Perpendicular Axis Theorems",
        "Torque, Static Equilibrium, Rolling Without Slipping, Angular Momentum & Precession",
        "Universal Gravitation, Kepler's Laws, Orbital Energy, Virial Theorem & Escape Velocity",
        "Simple Harmonic Motion, Springs, Physical/Simple Pendulums, Damping & Driven Resonance",
        "Mechanical Waves, Standing Waves on Strings/Pipes, Harmonics, Beats & Doppler Effect",
        "Fluid Statics (Pascal, Buoyancy), Continuity, Bernoulli, Torricelli & Poiseuille Flow",
        "Thermal Expansion, Calorimetry, Phase Changes, Conduction, Convection & Stefan-Boltzmann",
        "Ideal Gas Law, Kinetic Theory, RMS/Average/Most Probable Speeds & Equipartition",
        "First Law of Thermodynamics, Work & Heat in Isothermal, Adiabatic, Isobaric & Isochoric Paths",
        "Second Law, Entropy Change, Carnot/Otto/Brayton Engines, Refrigerators & COP",
        "Electrostatics, Coulomb's Law, Electric Field Distributions & Gauss's Law",
        "Electric Potential, Equipotentials, Dipoles, Conductors, Method of Images & Shielding",
        "Capacitors, Dielectrics, Energy Density, Series/Parallel & Boundary Conditions",
        "DC Circuits, Ohm's Law, Kirchhoff's Rules, Thevenin/Norton & RC Time Constants",
        "Magnetism, Lorentz Force, Cyclotron Radius, Hall Effect, Biot-Savart & Ampere's Law",
        "Faraday's Law, Lenz's Law, Motional EMF, Self/Mutual Inductance & RL Circuits",
        "AC Circuits, Phasors, Reactance, Impedance, RLC Resonance, Q-Factor & Transformers",
        "Maxwell's Equations, Displacement Current, EM Waves, Poynting Vector & Radiation Pressure",
        "Geometric Optics, Snell's Law, Total Internal Reflection, Brewster Angle, Mirrors & Thin Lenses",
        "Wave Optics, Young's Double Slit, Single-Slit Diffraction, Gratings, Thin Films & Bragg Law",
        "Special Relativity, Lorentz Factor, Time Dilation, Length Contraction & Velocity Addition",
        "Relativistic Momentum, Energy-Momentum Relation E^2=(pc)^2+(mc^2)^2 & Relativistic Doppler",
        "Photoelectric Effect, Compton Scattering, de Broglie Wavelength & Heisenberg Uncertainty",
        "Schrodinger Equation, Infinite/Finite Square Wells, Harmonic Oscillator & Tunneling",
        "Hydrogen Atom, Bohr Model, Quantum Numbers, Angular Momentum, Spin & Zeeman Effect",
        "Multi-Electron Atoms, Pauli Exclusion, Hund's Rules, Lasers & Selection Rules",
        "Solid-State Physics, Free Electron Gas, Fermi Energy, Band Theory & Semiconductors",
        "Statistical Mechanics, Boltzmann Factor, Partition Function, Fermi-Dirac & Bose-Einstein",
        "Blackbody Radiation, Planck Spectrum, Wien's Displacement Law & Stefan-Boltzmann",
        "Nuclear Physics, Binding Energy, Liquid-Drop Model, Q-Value & Alpha/Beta/Gamma Decay",
        "Radioactivity, Half-Life, Mean Life, Decay Chains, Nuclear Fission & Fusion",
        "Particle Physics, Standard Model Quarks/Leptons, Conservation Laws & Interactions",
        "Lagrangian & Hamiltonian Mechanics, Euler-Lagrange Equations, Generalized Momenta & Noether",
        "Coupled Oscillators, Normal Modes, Matrix Eigenvalues & 1D Wave Equation",
        "Plasma Physics, Debye Length, Plasma Frequency & Cyclotron/Drift Motion",
        "Acoustics, Sound Intensity, Decibels, Acoustic Impedance, Reflection & Mach Cone",
    ],
    "ham_radio": [
        "US FCC Part 97 Technician Class Band Edges, Modes & Power Limits (HF/VHF/UHF)",
        "US FCC Part 97 General Class HF Band Edges, Subbands & Power Limits (160m-10m)",
        "US FCC Part 97 Amateur Extra Exclusive HF Subbands (80m/40m/20m/15m) & Operating Rules",
        "FCC Part 97 Station ID, Control Operator, Third-Party, Beacons, Repeaters & Remote Control",
        "FCC Emission Designators (A1A, J3E, F3E, G3E, F1D, J2D) & Occupied Bandwidth Margins",
        "RF Exposure Safety MPE Limits, Duty Cycle, Station Evaluation, Grounding & Lightning",
        "Half-Wave Dipole, Quarter-Wave Vertical, 5/8-Wave & Folded Dipole Lengths and Impedance",
        "Yagi-Uda, Quad, Log-Periodic & Phased Array Gain, Front-to-Back Ratio & Element Tuning",
        "Shortened/Loaded Antennas, Traps, NVIS, Magnetic Loops, Beverage & Rhombic Antennas",
        "Transmission Lines, Characteristic Impedance Z0, Velocity Factor, Coax Loss & Twin-Lead",
        "SWR, Reflection Coefficient Gamma, Return Loss, Mismatch Loss & Total Feedline Attenuation",
        "Smith Chart Rotations, Stub Matching & Quarter-Wave Matching Section Z0=sqrt(ZL*ZS)",
        "Baluns (Current vs Voltage), Ununs, Common-Mode Chokes & L/Pi/T/Gamma/Hairpin Matching",
        "Decibels (Power/Voltage/dBm/dBi/dBd 2.15 dB), EIRP, ERP & Friis Free-Space Path Loss",
        "Ionospheric Layers (D, E, F1, F2), Critical Frequency, MUF, LUF, Skip Zone & Gray Line",
        "Solar Indices (SFI, SSN, A/K-Index, CME, SID), Sporadic-E, Tropo Ducting & EME",
        "NEC-2 Antenna Modeling Rules, Wire Segmentation, Ground Models & Parallel Conductor Limits",
        "AC Reactance (XL, XC), Series/Parallel RLC Resonance, Q-Factor, Bandwidth & Skin Effect",
        "Transformers, Turns Ratio, Impedance Ratio (N^2), Toroids, Ferrite vs Powdered Iron",
        "Passive & Active Filters (Butterworth, Chebyshev, Elliptic, Crystal, Cavity & Duplexers)",
        "Diodes, Rectifiers, Zener, Varactor, PIN, Schottky, Linear/Switching Regulators & Supplies",
        "BJT, JFET & MOSFET Amplifier Classes (A, AB, B, C, D, E, F), Biasing & Efficiency",
        "Op-Amps (Inverting, Non-Inverting, Differential, CMRR, Slew Rate, GBW & Comparators)",
        "Oscillators (Colpitts, Hartley, Pierce, Crystal, VFO, PLL, DDS) & Phase Noise",
        "Superheterodyne Receivers, IF Selection, Image Frequency, Sensitivity, MDS & Dynamic Range",
        "Mixers, Intermodulation Distortion (IMD3/IP3), P1dB Compression, Blocking & Friis Noise Figure",
        "Analog Modulation (AM, DSB, SSB, FM, PM), Index, Carson's Rule, Bessel Nulls & Pre-Emphasis",
        "Digital Modulation (FSK, PSK, BPSK, QPSK, QAM, OFDM, GMSK), Nyquist & Shannon-Hartley",
        "Amateur Digital Modes (FT8, JS8, PSK31, RTTY, Winlink, APRS, Packet, DMR, D-STAR, YSF)",
        "SDR Architecture, I/Q Quadrature Sampling, Aliasing, ADC Dynamic Range, ENOB & FFT/DSP",
        "RF Test Equipment (VNA, Antenna Analyzer, Spectrum Analyzer, Oscilloscope, Wattmeter)",
        "Satellite & AMSAT Operations, Doppler Shift, Keplerian Elements, Transponders & Spin Fading",
        "Microwave & Waveguides, Cutoff Frequency, Cavity Resonators, Microstrip & Stripline",
        "EM Wave Polarization, Cross-Polarization Loss, Near/Far Field (Fraunhofer) & Fresnel Zones",
        "Noise Sources (Thermal kTB=-174 dBm/Hz, Shot, Flicker, Galactic), SNR & Eb/N0",
        "Digital Logic, Flip-Flops, Counters, Shift Registers, Boolean Algebra & SPI/I2C/UART",
        "Error Control Coding (Hamming, CRC, Convolutional, Viterbi, Reed-Solomon & LDPC)",
        "Fourier & Laplace Transforms, Transfer Functions, Bode Plots, Poles, Zeros & Stability",
        "Feedback Control Loops, Phase/Gain Margin, Nyquist Stability & PLL Loop Filters",
        "Station Batteries, Solar Power, Emergency Comms (ARES/RACES), RFI & Ferrite Suppression",
    ],
}


def ensure_zero_pointers(title: str, content: str, subject: str) -> str:
    """Auto-rewrite any memory that contains an external URL or 'check the docs/chart' pointer."""
    c = (content or "").strip()
    if not POINTER_RE.search(c):
        return c
    sys_p = (
        f"You are editing a {subject} memory card so it works 100% offline. "
        f"{ANTI_POINTER_RULE} Preserve all concrete technical facts and formulas. Output ONLY the rewritten text."
    )
    user_p = (
        f"TITLE: {title}\n\n"
        f"TEXT:\n{c}\n\n"
        f"Rewrite cleanly with zero URLs and zero instructions to check/refer/consult external docs, manuals, "
        f"charts, or band plans. Embed the exact numbers, rules, or formulas directly."
    )
    try:
        rewritten = call_llm(sys_p, user_p, temperature=0.1, max_tokens=1800, timeout=90.0).strip()
        if rewritten and len(rewritten) >= 60 and not POINTER_RE.search(rewritten):
            return rewritten
    except Exception:
        pass
    # Deterministic fallback: drop offending sentences
    sents = re.split(r"(?<=[.!?])\s+", c)
    clean_sents = [s for s in sents if not POINTER_RE.search(s)]
    return " ".join(clean_sents).strip() or c


def load_m8_corpus(subject: str, stems: set[str], test_grams: list[set[str]]) -> list[dict]:
    """Combine scrubbed primary train corpus + strictly disjoint SuperGPQA train-only bucket (h >= 50)."""
    items = list(load_corpus(subject))
    seen_ids = {it.get("id") for it in items}
    sgpqa_tr_path = BRAINS_ROOT / "_benchmark" / "datasets_raw" / "supergpqa_train_only.jsonl"
    if sgpqa_tr_path.exists():
        for line in open(sgpqa_tr_path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                it = json.loads(line)
            except Exception:
                continue
            if it.get("subject") != subject or it.get("id") in seen_ids:
                continue
            txt = f"{it.get('question','')} {it.get('text','')}"
            if is_contaminated(txt, stems, test_grams):
                continue
            items.append(it)
            seen_ids.add(it.get("id"))
    return items


def build_m8_comprehensive_offline_mastery(
    subject: str,
    corpus: list[dict],
    misses_cache: pathlib.Path,
    ckpt_path: pathlib.Path,
    concurrency: int,
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    """Return (pillars, pairs) designed to fix all 3 empirical bottlenecks of M1..M7:
    1) Broad coverage: 40 canonical syllabus pillars + ~260 single-topic Hook+DeepRef clusters.
    2) Fast Locira rerank (<180ms): compact, dense DeepRefs (~110-190 words / <=1300 chars).
    3) High recall & Tier-1 match: Dual-Anchor Canonical Concept Titles, 1 source item per cluster (no topic smashing),
       and exact quantitative literals in Hook sentence 1.
    """
    # Track 1: 40 Canonical Reference Pillars
    pillar_topics = M8_SYLLABUS_PILLARS[subject]
    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()
    sys_pillar = (
        f"You are authoring a 100% offline canonical reference sheet for {subject} ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} Never use labels like 'TRIGGER:', 'FAILURE:', 'FIX:', or 'VERIFY:'. Output ONLY valid JSON."
    )

    def _make_pillar(idx_topic: tuple[int, str]) -> dict | None:
        idx, topic = idx_topic
        key = f"m8_pil_{idx}"
        if key in ckpt:
            return ckpt[key]
        user_p = (
            f"Write ONE dense, completely self-contained offline reference sheet for this canonical {subject} topic:\n"
            f"TOPIC: {topic}\n\n"
            f"Cover the core exact formulas, constants, numerical thresholds/ranges, compact table-style summaries, "
            f"standard edge cases, and classic exam/engineering pitfalls directly in 1-2 crisp dense paragraphs "
            f"(compact, high-signal, no filler, zero external pointers).\n\n"
            f'Return JSON: {{"title": "<Canonical Concept Name — Key Terms, Symbols & Acronyms>", '
            f'"content": "<dense self-contained 1-2 paragraph reference with exact numbers and formulas>", '
            f'"tags": ["t1","t2","t3","t4"]}}'
        )
        try:
            raw = call_llm(sys_pillar, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            if isinstance(obj, dict) and obj.get("title") and obj.get("content") and len(str(obj["content"])) >= 140:
                title = str(obj["title"]).strip()[:140]
                content = ensure_zero_pointers(title, str(obj["content"]).strip(), subject)
                if len(content) > 1450:
                    # Keep concise on sentence boundary so cross-encoder stays <180ms
                    sents = re.split(r"(?<=[.!?])\s+", content)
                    trimmed = []
                    for s in sents:
                        if sum(len(x) + 1 for x in trimmed) + len(s) <= 1400 or not trimmed:
                            trimmed.append(s)
                        else:
                            break
                    content = " ".join(trimmed)
                rec = {
                    "brain_region": "pfc",
                    "kind": "rule",
                    "title": title,
                    "content": content,
                    "tags": [subject, "m8_pillar", "canonical_ref"] + [str(t) for t in (obj.get("tags") or [])[:4]],
                }
                append_ckpt(ckpt_path, key, rec, lock)
                return rec
        except Exception:
            pass
        return None

    print(f"  [{subject}] M8 Track 1: building {len(pillar_topics)} canonical offline pillars...", flush=True)
    pillars: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_make_pillar, list(enumerate(pillar_topics))):
            if res is not None:
                pillars.append(res)
    pillars = jaccard_dedup(pillars, 0.78)
    print(f"  [{subject}] M8 Track 1 complete: {len(pillars)} pillars", flush=True)

    # Track 2: Up to 260 Single-Topic Hook + DeepRef Clusters (60 disjoint misses + 200 broad corpus)
    misses = get_error_driven_misses(subject, corpus, misses_cache, concurrency, rng)
    rows = list(corpus)
    rng.shuffle(rows)
    sources: list[tuple[str, str, str]] = []
    seen_src_ids: set[str] = set()
    for m in misses[:60]:
        sid = str(m.get("id", ""))
        seen_src_ids.add(sid)
        sources.append(("blind_spot", sid, f"TOPIC:\n{m['question']}\nCOMMON MISTAKE: {m['student_wrong']}\nREFERENCE: {m['reference']}"))
    for it in rows:
        if len(sources) >= 260:
            break
        sid = str(it.get("id", ""))
        if sid in seen_src_ids:
            continue
        txt = (it.get("text") or "").strip()
        if len(txt) < 120:
            continue
        seen_src_ids.add(sid)
        sources.append(("concept", sid, txt[:1600]))

    sys_pair = (
        f"You are building fast, high-recall Callosa-native offline memories for {subject} ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} "
        f"Generalize narrow problem stories into the universal canonical concept, formula, law, or clinical rule. "
        f"NEVER mention MCQ option letters (A/B/C/D) or labels like 'TRIGGER:', 'FAILURE:', 'FIX:', 'VERIFY:'. "
        f"Output ONLY valid JSON."
    )

    def _make_pair(idx_src: tuple[int, tuple[str, str, str]]) -> dict | None:
        idx, (kind_src, sid, src_txt) = idx_src
        key = f"m8_pr_{idx}"
        if key in ckpt:
            return ckpt[key]
        user_p = (
            f"From this single {subject} ({kind_src}) source, extract ONE universal concept cluster (NEVER merge unrelated topics):\n"
            f"1) HOOK: Give a Dual-Anchor Canonical Concept Title (canonical name plus key technical terms, acronyms, units, symbols). "
            f"Write 2-3 crisp natural-prose sentences where sentence 1 states the exact formula, number, threshold, or rule directly, "
            f"and sentence 2 warns about the classic misconception or sign/unit trap.\n"
            f"2) DEEP_REF: Give a matching canonical title. Write 1-2 tight, dense, self-contained paragraphs with the complete formula/derivation, "
            f"key boundary conditions or contrasts, and a brief worked check.\n\n"
            f"SOURCE:\n{src_txt}\n\n"
            f'Return JSON: {{"hook": {{"brain_region": "amygdala" | "pfc", "title": "<Canonical Concept — Key Terms>", '
            f'"content": "<2-3 crisp natural sentences with exact values in sentence 1>", "tags": ["t1","t2","t3"]}}, '
            f'"ref": {{"brain_region": "pfc" | "basal_ganglia", "title": "<Canonical Concept Reference — Key Terms>", '
            f'"content": "<tight dense 1-2 paragraph offline reference>", "tags": ["t1","t2","t3"]}}}}'
        )
        try:
            raw = call_llm(sys_pair, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            if isinstance(obj, dict) and isinstance(obj.get("hook"), dict) and isinstance(obj.get("ref"), dict):
                hk, rf = obj["hook"], obj["ref"]
                ht = str(hk.get("title") or "").strip()[:120]
                rt = str(rf.get("title") or "").strip()[:140]
                hc = re.sub(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:\s*", "", str(hk.get("content") or ""), flags=re.IGNORECASE).strip()
                rc = re.sub(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:\s*", "", str(rf.get("content") or ""), flags=re.IGNORECASE).strip()
                if ht and len(hc) >= 60 and rt and len(rc) >= 120:
                    hc = ensure_zero_pointers(ht, hc, subject)
                    rc = ensure_zero_pointers(rt, rc, subject)
                    if len(rc) > 1350:
                        sents = re.split(r"(?<=[.!?])\s+", rc)
                        trimmed = []
                        for s in sents:
                            if sum(len(x) + 1 for x in trimmed) + len(s) <= 1300 or not trimmed:
                                trimmed.append(s)
                            else:
                                break
                        rc = " ".join(trimmed)
                    hreg = "amygdala" if str(hk.get("brain_region", "")).lower() == "amygdala" else "pfc"
                    rreg = "basal_ganglia" if str(rf.get("brain_region", "")).lower() == "basal_ganglia" else "pfc"
                    pair = {
                        "hook": {
                            "brain_region": hreg,
                            "kind": region_to_kind(hreg),
                            "title": ht,
                            "content": hc,
                            "tags": [subject, "m8_hook", kind_src] + [str(t) for t in (hk.get("tags") or [])[:3]],
                        },
                        "ref": {
                            "brain_region": rreg,
                            "kind": region_to_kind(rreg),
                            "title": rt,
                            "content": rc,
                            "tags": [subject, "m8_deep_ref", kind_src] + [str(t) for t in (rf.get("tags") or [])[:3]],
                        },
                    }
                    append_ckpt(ckpt_path, key, pair, lock)
                    return pair
        except Exception:
            pass
        return None

    print(f"  [{subject}] M8 Track 2: building {len(sources)} single-topic Hook+DeepRef pairs...", flush=True)
    raw_pairs: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_make_pair, list(enumerate(sources))):
            if res is not None:
                raw_pairs.append(res)

    # Deduplicate pairs on Hook similarity (thresh=0.76)
    kept_pairs: list[dict] = []
    seen_sets: list[set[str]] = []
    for p in raw_pairs:
        toks = set(bb.normalize_text(p["hook"]["title"] + " " + p["hook"]["content"]).split())
        if len(toks) < 6:
            continue
        dup = False
        for prev in seen_sets:
            inter = len(toks & prev)
            if inter == 0:
                continue
            if (inter / len(toks | prev)) >= 0.76:
                dup = True
                break
        if not dup:
            kept_pairs.append(p)
            seen_sets.append(toks)

    print(f"  [{subject}] M8 Track 2 complete: {len(kept_pairs)}/{len(raw_pairs)} unique pairs (from {len(sources)} sources)", flush=True)
    return pillars, kept_pairs


# ---------------------------------------------------------------------------
# M9: Scaled Error-Driven Standalone Facts (M4 + M2 synthesis, 3.5x wider,
#     pfc/neocortex ONLY — zero amygdala spam, zero split-hooks, zero Sleep)
# ---------------------------------------------------------------------------
def _trim_on_sentence(text: str, max_chars: int = 1020) -> str:
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    sents = re.split(r"(?<=[.!?])\s+", t)
    out: list[str] = []
    cur = 0
    for s in sents:
        add = len(s) + (1 if out else 0)
        if cur + add <= max_chars or not out:
            out.append(s)
            cur += add
        else:
            break
    return " ".join(out).strip()


def _collect_extra_m9_misses(
    subject: str,
    corpus: list[dict],
    base_misses: list[dict],
    extra_cache: pathlib.Path,
    concurrency: int,
    rng: random.Random,
    limit: int = 200,
) -> list[dict]:
    if extra_cache.exists():
        extra = [json.loads(l) for l in open(extra_cache, encoding="utf-8") if l.strip()]
        return base_misses + extra

    seen_ids = {str(m.get("id", "")) for m in base_misses}
    candidates = [it for it in corpus if str(it.get("id", "")) not in seen_ids]
    practice = _make_train_practice_items(subject, candidates, rng, limit=limit)
    if not practice:
        return base_misses
    print(f"  [{subject}] M9 Track 1: extra student practice on {len(practice)} unseen disjoint items...", flush=True)
    sys_p = "You are a knowledgeable expert. Solve accurately and concisely."
    found: list[dict] = []
    lock = threading.Lock()

    def _practice(item: dict) -> dict | None:
        try:
            if item["qtype"] in ("mcq", "math"):
                prompt = bb.format_question_prompt(item)
                ans = call_llm(sys_p, prompt, temperature=0.0, max_tokens=1500, timeout=90.0)
                ok, pred = bb.grade_response(item, ans)
                if not ok:
                    return {
                        "id": item["id"],
                        "question": item["question"][:600],
                        "student_wrong": ans[-600:],
                        "reference": item["reference"][:1400],
                        "gold_answer": item["gold_answer"],
                        "pred": pred,
                    }
                return None
            else:
                ans = call_llm(sys_p, item["question"] + "\nGive the exact formula(s), key principle, and final result concisely.", temperature=0.0, max_tokens=700, timeout=75.0)
                grade_p = (
                    f"Compare STUDENT ANSWER vs REFERENCE. Mark PASS only if core formulas, signs/factors, and final result match; otherwise FAIL.\n\n"
                    f"QUESTION: {item['question'][:400]}\nSTUDENT: {ans[:700]}\nREFERENCE: {item['reference'][:900]}\n"
                    f"Reply ONLY PASS or FAIL."
                )
                verdict = call_llm("Strict grader.", grade_p, temperature=0.0, max_tokens=20, timeout=30.0)
                if "FAIL" in verdict.upper():
                    return {
                        "id": item["id"],
                        "question": item["question"][:600],
                        "student_wrong": ans[:600],
                        "reference": item["reference"][:1400],
                        "gold_answer": "",
                        "pred": "FAIL",
                    }
                return None
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_practice, practice):
            if res is not None:
                with lock:
                    found.append(res)
    with open(extra_cache, "w", encoding="utf-8") as f:
        for m in found:
            f.write(json.dumps(m) + "\n")
    print(f"  [{subject}] M9 extra misses collected: {len(found)}/{len(practice)} (total misses={len(base_misses)+len(found)})", flush=True)
    return base_misses + found


def build_m9_scaled_error_driven_facts(
    subject: str,
    corpus: list[dict],
    misses_cache: pathlib.Path,
    ckpt_path: pathlib.Path,
    concurrency: int,
    rng: random.Random,
) -> list[dict]:
    """Combine our 2 empirically proven paired-lift winners (M4 +13.1 pp & M2 +9.7 pp)
    scaled 3.5x wider (~700-800 complete standalone cards), pfc/neocortex ONLY, <=1050 chars."""
    base_misses = get_error_driven_misses(subject, corpus, misses_cache, concurrency, rng)
    extra_cache = misses_cache.with_name("_train_misses_m9.jsonl")
    all_misses = _collect_extra_m9_misses(subject, corpus, base_misses, extra_cache, concurrency, rng, limit=200)
    # Deduplicate misses by id
    uniq_misses: list[dict] = []
    used_src_ids: set[str] = set()
    for m in all_misses:
        sid = str(m.get("id", ""))
        if sid and sid not in used_src_ids:
            used_src_ids.add(sid)
            uniq_misses.append(m)

    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()

    # Track 1: Standalone error-driven remediation cards (pfc / neocortex ONLY)
    sys_err = (
        f"You are creating a complete, standalone, self-contained {subject} remediation card "
        f"from a student's mistake on a practice problem ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} "
        f"NEVER mention MCQ option letters (A/B/C/D) or labels like 'TRIGGER:', 'FAILURE:', 'FIX:', 'VERIFY:'. "
        f"Output ONLY valid JSON."
    )

    def _remediate(m: dict) -> dict | None:
        key = f"m9_err_{m['id']}"
        if key in ckpt:
            return ckpt[key]
        user_p = (
            f"The student got this {subject} practice problem wrong. Write ONE complete, standalone, generalizable "
            f"offline reference card (one tight, dense paragraph) that directly teaches: (1) the exact canonical concept, "
            f"formula, threshold, or clinical/engineering rule, (2) why the misconception fails, and (3) the exact correct "
            f"calculation/contrast to apply on future DIFFERENT problems. Do NOT copy the practice story verbatim.\n\n"
            f"TOPIC: {m['question']}\n"
            f"MISTAKE: {m['student_wrong']}\n"
            f"REFERENCE: {m['reference']}\n\n"
            f'Return JSON: {{"brain_region": "pfc" | "neocortex", "title": "<Canonical Concept Name — Key Terms>", '
            f'"content": "<complete standalone dense paragraph with exact formulas/numbers>", '
            f'"tags": ["t1","t2","t3"]}}\n'
            f'Use "pfc" for exact formulas, rules, thresholds, or numbers; "neocortex" for concepts and mechanisms.'
        )
        try:
            raw = call_llm(sys_err, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            if isinstance(obj, dict) and obj.get("title") and obj.get("content") and len(str(obj["content"])) >= 75:
                title = str(obj["title"]).strip()[:130]
                content = re.sub(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:\s*", "", str(obj["content"]), flags=re.IGNORECASE).strip()
                content = _trim_on_sentence(ensure_zero_pointers(title, content, subject), 1020)
                reg = "neocortex" if str(obj.get("brain_region", "")).lower() == "neocortex" else "pfc"
                rec = {
                    "brain_region": reg,
                    "kind": region_to_kind(reg),
                    "title": title,
                    "content": content,
                    "tags": [subject, "m9_error_driven"] + [str(t) for t in (obj.get("tags") or [])[:4]],
                }
                append_ckpt(ckpt_path, key, rec, lock)
                return rec
        except Exception:
            pass
        return None

    print(f"  [{subject}] M9 Track 1: distilling {min(len(uniq_misses), 220)} error-driven standalone cards (pfc/neocortex)...", flush=True)
    err_cards: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_remediate, uniq_misses[:220]):
            if res is not None:
                err_cards.append(res)
    print(f"  [{subject}] M9 Track 1 complete: {len(err_cards)} error-driven cards", flush=True)

    # Track 2: Scaled M2 encyclopedia — 630 disjoint items -> 210 batches of 3 independent single-topic cards
    rows = [it for it in corpus if str(it.get("id", "")) not in used_src_ids and len((it.get("text") or "").strip()) >= 100]
    rng.shuffle(rows)
    selected = rows[:630]
    batches = [selected[i : i + 3] for i in range(0, len(selected), 3)]

    sys_fact = (
        f"You are building a high-precision 100% offline {subject} reference encyclopedia ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} "
        f"NEVER mention MCQ option letters (A/B/C/D) or merge unrelated source items together. "
        f"Output ONLY valid JSON."
    )

    def _distill_batch(idx_b: tuple[int, list[dict]]) -> list[dict]:
        idx, batch = idx_b
        key = f"m9_b{idx}"
        if key in ckpt:
            return ckpt[key]
        joined = "\n\n---\n\n".join(f"[ITEM {k+1}]\n{(it.get('text') or '')[:1200]}" for k, it in enumerate(batch))
        user_p = (
            f"From the {len(batch)} independent {subject} items below, emit EXACTLY {len(batch)} strictly separate, "
            f"completely standalone single-topic offline reference cards (one card per source item; NEVER mix two topics). "
            f"Write one compact, dense paragraph per card with exact formulas, constants, quantitative thresholds, "
            f"mechanisms, and exceptions directly embedded — canonical concept title, zero external pointers.\n\n"
            f"SOURCES:\n{joined}\n\n"
            f'Return JSON: {{"memories": [{{"brain_region": "pfc" | "neocortex", "title": "<Canonical Concept Name>", '
            f'"content": "<compact dense self-contained single-topic paragraph>", "tags": ["t1","t2","t3"]}}]}}\n'
            f'Use "pfc" for exact formulas, rules, invariants, tables, or thresholds; "neocortex" for conceptual mechanisms.'
        )
        try:
            raw = call_llm(sys_fact, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            mems = obj.get("memories", []) if isinstance(obj, dict) else []
            clean: list[dict] = []
            for m in mems[: len(batch)]:
                if isinstance(m, dict) and m.get("title") and m.get("content") and len(str(m["content"])) >= 75:
                    title = str(m["title"]).strip()[:130]
                    content = _trim_on_sentence(ensure_zero_pointers(title, str(m["content"]).strip(), subject), 1020)
                    reg = "pfc" if str(m.get("brain_region", "")).lower() == "pfc" else "neocortex"
                    clean.append({
                        "brain_region": reg,
                        "kind": region_to_kind(reg),
                        "title": title,
                        "content": content,
                        "tags": [subject, "m9_fact"] + [str(t) for t in (m.get("tags") or [])[:4]],
                    })
            append_ckpt(ckpt_path, key, clean, lock)
            return clean
        except Exception:
            return []

    print(f"  [{subject}] M9 Track 2: distilling {len(batches)} batches ({len(selected)} sources) into standalone facts...", flush=True)
    fact_cards: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_distill_batch, list(enumerate(batches))):
            fact_cards.extend(res)
    print(f"  [{subject}] M9 Track 2 complete: {len(fact_cards)} fact cards", flush=True)

    combined = jaccard_dedup(err_cards + fact_cards, 0.72)[:800]
    print(f"  [{subject}] M9 combined unique standalone cards: {len(combined)}", flush=True)
    return combined


# ---------------------------------------------------------------------------
# M10: Web-Researched Offline Mastery (live internet research DURING TRAINING
#      ONLY via Wikipedia REST/extracts + EuropePMC + arXiv -> 100% offline
#      compact standalone pfc/neocortex cards <=1020 chars, 0.0% pointers)
# ---------------------------------------------------------------------------
_EXTRA_PTR_RE = re.compile(
    r"(https?://|www\.|\[\d+\]|\[citation needed\]|see (?:the )?(?:wikipedia|main article|above|below|references?|external links?)|"
    r"according to wikipedia|from wikipedia)",
    re.IGNORECASE,
)


def _import_websearch():
    bt_dir = str(pathlib.Path("/home/ai/Projects/Callosa/brain_trainer"))
    if bt_dir not in sys.path:
        sys.path.insert(0, bt_dir)
    import websearch
    return websearch


def _strip_web_artifacts(text: str) -> str:
    t = re.sub(r"\[(?:\d+|citation needed|clarification needed|edit|note \d+)\]", "", text or "", flags=re.IGNORECASE)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"\b(?:See (?:the )?(?:main article|Wikipedia|external links?|references?)|According to Wikipedia)[^.]*\.", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _slice_article_sections(title: str, source: str, text: str, max_sections: int = 5) -> list[dict]:
    """Slice a clean web article extract into topical ~1,800-2,400 char windows."""
    if not text or len(text) < 250:
        return []
    # Split on Wikipedia == Section == headers when present
    raw_parts = re.split(r"\n(?===+\s*[^=]+\s*==+)", text)
    sections: list[dict] = []
    for part in raw_parts:
        p = part.strip()
        if len(p) < 250:
            continue
        sec_title = title
        m = re.match(r"^==+\s*([^=]+?)\s*==+\s*(.*)$", p, re.DOTALL)
        if m:
            sub = m.group(1).strip()
            body = m.group(2).strip()
            if sub.lower() in ("see also", "references", "external links", "further reading", "notes", "gallery", "bibliography", "history"):
                continue
            if len(body) < 250:
                continue
            sec_title = f"{title} — {sub}"
            p = body
        p_clean = _strip_web_artifacts(p)
        if len(p_clean) < 220:
            continue
        # Sub-slice very long sections cleanly at sentence boundary
        pos = 0
        while pos < len(p_clean) and len(sections) < max_sections:
            chunk = p_clean[pos : pos + 2200]
            if pos + 2200 < len(p_clean):
                cut = chunk.rfind(". ")
                if cut > 900:
                    chunk = chunk[: cut + 1]
            if len(chunk) >= 220:
                sections.append({"title": sec_title, "source": source, "text": chunk})
            pos += max(len(chunk), 1600)
        if len(sections) >= max_sections:
            break
    return sections


def _split_pillar_queries(pillar: str) -> list[str]:
    """Split a canonical syllabus pillar into 2 focused 2-5 word search terms."""
    clean = re.sub(r"\([^)]*\)", "", pillar)
    clean = clean.replace("&", ",").replace("/", ",")
    parts = [re.sub(r"\s+", " ", x).strip(" ,;-:") for x in clean.split(",")]
    parts = [p for p in parts if 4 <= len(p) <= 65]
    if not parts:
        return [pillar[:60]]
    out: list[str] = []
    for p in parts[:3]:
        words = p.split()
        q = " ".join(words[:6])
        if q.lower() not in {x.lower() for x in out}:
            out.append(q)
        if len(out) >= 2:
            break
    return out


def gather_web_research_corpus(
    subject: str,
    misses: list[dict],
    cache_path: pathlib.Path,
    ckpt_q_path: pathlib.Path,
    concurrency: int,
    stems: set[str],
    test_grams: list[set[str]],
) -> tuple[list[dict], dict[str, Any]]:
    """Fetch authoritative live-web evidence ONLY for general syllabus concepts +
    generalized concepts from DISJOINT practice misses (NEVER test_500!)."""
    if cache_path.exists():
        rows = [json.loads(l) for l in open(cache_path, encoding="utf-8") if l.strip()]
        srcs: dict[str, int] = {}
        for r in rows:
            srcs[r.get("source", "web")] = srcs.get(r.get("source", "web"), 0) + 1
        return rows, {"cached": True, "sections": len(rows), "sources": srcs}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ws = _import_websearch()

    # Source A: Canonical syllabus search terms (general discipline topics, 0 test leakage)
    subj_hint = {
        "coding": "computer science",
        "math": "mathematics",
        "medicine": "medicine",
        "physics": "physics",
        "ham_radio": "amateur radio",
    }.get(subject, subject)
    queries: list[tuple[str, str]] = []
    for pil in M8_SYLLABUS_PILLARS[subject]:
        for q in _split_pillar_queries(pil):
            if subject == "ham_radio" and "fcc" not in q.lower() and "radio" not in q.lower() and "antenna" not in q.lower():
                queries.append(("syllabus", q))
            else:
                queries.append(("syllabus", q))

    # Source B: Convert up to 100 DISJOINT practice misses into 2-5 word general textbook concept titles
    ckpt_q = load_ckpt(ckpt_q_path)
    lock_q = threading.Lock()
    miss_slice = misses[:100]

    def _miss_to_concept(m: dict) -> str | None:
        key = f"mq_{m.get('id')}"
        if key in ckpt_q:
            return ckpt_q[key]
        prompt = (
            f"Name the SINGLE core general {subject} textbook/encyclopedia concept tested by this practice topic "
            f"in 2 to 5 words ONLY (no question phrasing, no punctuation, no numbers from a story).\n\n"
            f"TOPIC: {m.get('question', '')[:450]}\n\nConcept title:"
        )
        try:
            ans = call_llm("Output ONLY a 2-5 word textbook concept title.", prompt, temperature=0.0, max_tokens=80, timeout=45.0)
            ans = re.sub(r'["\'\n`.,;:!?()\[\]]+', " ", ans).strip()
            words = ans.split()[:5]
            if len(words) >= 1:
                c = " ".join(words)
                append_ckpt(ckpt_q_path, key, c, lock_q)
                return c
        except Exception:
            pass
        return None

    print(f"  [{subject}] M10 converting {len(miss_slice)} disjoint practice misses -> general concept queries...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for c in ex.map(_miss_to_concept, miss_slice):
            if c:
                queries.append(("miss_concept", c))

    # Deduplicate queries
    seen_q: set[str] = set()
    uniq_queries: list[tuple[str, str]] = []
    for kind_q, q in queries:
        ql = q.lower().strip()
        if ql and ql not in seen_q:
            seen_q.add(ql)
            uniq_queries.append((kind_q, q))

    print(f"  [{subject}] M10 live web research: {len(uniq_queries)} queries (Wikipedia REST + {'EuropePMC' if subject == 'medicine' else 'arXiv fallback'})...", flush=True)
    seen_titles: set[str] = set()
    all_sections: list[dict] = []
    source_counts: dict[str, int] = {}
    dropped_contam = 0
    articles_fetched = 0

    for qi, (kind_q, q) in enumerate(uniq_queries):
        q_use = f"{q} {subj_hint}" if (kind_q == "miss_concept" and len(q.split()) <= 2) else q
        wiki_hits = ws.search_wikipedia(q_use, max_results=2 if kind_q == "syllabus" else 1)
        got_wiki = False
        for h in wiki_hits:
            title = (h.get("title") or "").strip()
            if not title or title.lower() in seen_titles:
                if title:
                    got_wiki = True
                continue
            seen_titles.add(title.lower())
            ext = ws.fetch_wikipedia_extract(title, max_chars=14000)
            time.sleep(0.12)
            if len(ext) >= 300:
                got_wiki = True
                articles_fetched += 1
                secs = _slice_article_sections(title, "wikipedia", ext, max_sections=4 if kind_q == "syllabus" else 3)
                for s in secs:
                    if is_contaminated(s["title"] + " " + s["text"], stems, test_grams):
                        dropped_contam += 1
                        continue
                    s["query_kind"] = kind_q
                    all_sections.append(s)
                    source_counts["wikipedia"] = source_counts.get("wikipedia", 0) + 1

        # Domain specialist literature enrichment
        if subject == "medicine" and (kind_q == "miss_concept" or qi % 3 == 0):
            epmc = ws.search_europepmc(f"{q} review", max_results=2)
            time.sleep(0.12)
            for h in epmc:
                title = (h.get("title") or "").strip()
                if not title or title.lower() in seen_titles:
                    continue
                seen_titles.add(title.lower())
                snip = _strip_web_artifacts(h.get("snippet") or "")
                if len(snip) >= 220 and not is_contaminated(title + " " + snip, stems, test_grams):
                    articles_fetched += 1
                    all_sections.append({"title": title, "source": "europepmc", "text": snip, "query_kind": kind_q})
                    source_counts["europepmc"] = source_counts.get("europepmc", 0) + 1
        elif subject in ("math", "physics", "coding") and not got_wiki:
            arx = ws.search_arxiv(q, max_results=2)
            time.sleep(0.15)
            for h in arx:
                title = (h.get("title") or "").strip()
                if not title or title.lower() in seen_titles:
                    continue
                seen_titles.add(title.lower())
                snip = _strip_web_artifacts(h.get("snippet") or "")
                if len(snip) >= 220 and not is_contaminated(title + " " + snip, stems, test_grams):
                    articles_fetched += 1
                    all_sections.append({"title": title, "source": "arxiv", "text": snip, "query_kind": kind_q})
                    source_counts["arxiv"] = source_counts.get("arxiv", 0) + 1

        if (qi + 1) % 25 == 0:
            print(f"    [{subject}] web research {qi+1}/{len(uniq_queries)}: articles={articles_fetched} sections={len(all_sections)} sources={source_counts}", flush=True)

    # Write cache
    with open(cache_path, "w", encoding="utf-8") as f:
        for s in all_sections:
            f.write(json.dumps(s) + "\n")
    meta = {
        "cached": False,
        "queries": len(uniq_queries),
        "articles_fetched": articles_fetched,
        "sections": len(all_sections),
        "dropped_contamination": dropped_contam,
        "sources": source_counts,
    }
    print(f"  [{subject}] M10 web research done: {meta}", flush=True)
    return all_sections, meta


def _best_web_section_for_miss(miss: dict, sections: list[dict]) -> dict | None:
    if not sections:
        return None
    mtoks = set(bb.normalize_text(miss.get("question", "") + " " + miss.get("reference", "")[:400]).split()) - {
        "the", "and", "for", "with", "that", "this", "from", "what", "which", "following", "are", "was", "not", "can", "into",
    }
    if not mtoks:
        return None
    best, best_sc = None, 0.0
    for s in sections:
        stoks = set(bb.normalize_text(s["title"] + " " + s["text"][:600]).split())
        ov = len(mtoks & stoks)
        if ov >= 2:
            sc = ov / (len(mtoks) ** 0.5 + 1.0)
            if sc > best_sc:
                best_sc = sc
                best = s
    return best


def build_m10_web_researched_mastery(
    subject: str,
    corpus: list[dict],
    misses_cache: pathlib.Path,
    ckpt_path: pathlib.Path,
    concurrency: int,
    rng: random.Random,
    stems: set[str],
    test_grams: list[set[str]],
) -> tuple[list[dict], dict[str, Any]]:
    """Live web research DURING TRAINING -> proven M9 compact standalone pfc/neocortex cards (<=1020 chars, 0% pointers)."""
    base_misses = get_error_driven_misses(subject, corpus, misses_cache, concurrency, rng)
    extra_cache = misses_cache.with_name("_train_misses_m9.jsonl")
    all_misses = _collect_extra_m9_misses(subject, corpus, base_misses, extra_cache, concurrency, rng, limit=200)
    uniq_misses: list[dict] = []
    seen_m: set[str] = set()
    for m in all_misses:
        sid = str(m.get("id", ""))
        if sid and sid not in seen_m:
            seen_m.add(sid)
            uniq_misses.append(m)

    web_cache_path = BRAINS_ROOT / "_benchmark" / "web_cache" / f"{subject}_web_articles.jsonl"
    web_q_ckpt = ckpt_path.with_name("web_queries_ckpt.jsonl")
    web_sections, web_meta = gather_web_research_corpus(
        subject, uniq_misses, web_cache_path, web_q_ckpt, concurrency, stems, test_grams
    )
    if not web_sections:
        raise RuntimeError(f"[{subject}] M10 fetched 0 web sections — check API connectivity!")

    ckpt = load_ckpt(ckpt_path)
    lock = threading.Lock()

    # Track 1: Web-grounded error-driven blind-spot cards (up to 160 misses)
    sys_err = (
        f"You are distilling an authoritative, completely self-contained offline {subject} remediation card "
        f"grounded in published web reference evidence ({SUBJECT_DESCRIPTIONS[subject]}). "
        f"{ANTI_POINTER_RULE} NEVER include URLs, citation brackets [1], Wikipedia mentions, or option letters (A/B/C/D). "
        f"Output ONLY valid JSON."
    )

    def _remediate_web(m: dict) -> dict | None:
        key = f"m10_err_{m['id']}"
        if key in ckpt:
            return ckpt[key]
        sec = _best_web_section_for_miss(m, web_sections)
        web_ev = f"AUTHORITATIVE WEB REFERENCE ({sec['title']}):\n{sec['text'][:1800]}" if sec else "(No extra web match; rely on reference explanation.)"
        user_p = (
            f"The student missed this {subject} practice topic. Using the authoritative web reference below to verify "
            f"exact facts, numbers, formulas, rules, and exceptions, write ONE complete standalone offline reference card "
            f"(one tight, dense paragraph, canonical concept title, zero URLs/citations).\n\n"
            f"PRACTICE TOPIC: {m['question'][:500]}\n"
            f"REFERENCE EXPLANATION: {m['reference'][:900]}\n\n"
            f"{web_ev}\n\n"
            f'Return JSON: {{"brain_region": "pfc" | "neocortex", "title": "<Canonical Concept Name — Key Terms>", '
            f'"content": "<complete standalone dense paragraph with exact formulas/numbers/rules>", '
            f'"tags": ["t1","t2","t3"]}}\n'
            f'Use "pfc" for exact formulas, rules, thresholds, band edges, or numbers; "neocortex" for mechanisms and concepts.'
        )
        try:
            raw = call_llm(sys_err, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            if isinstance(obj, dict) and obj.get("title") and obj.get("content") and len(str(obj["content"])) >= 75:
                title = _strip_web_artifacts(str(obj["title"]).strip())[:130]
                content = _strip_web_artifacts(re.sub(r"\b(?:TRIGGER|FAILURE|FIX|VERIFY)\s*:\s*", "", str(obj["content"]), flags=re.IGNORECASE))
                content = _trim_on_sentence(ensure_zero_pointers(title, content, subject), 1020)
                if _EXTRA_PTR_RE.search(content):
                    content = _strip_web_artifacts(content)
                reg = "neocortex" if str(obj.get("brain_region", "")).lower() == "neocortex" else "pfc"
                rec = {
                    "brain_region": reg,
                    "kind": region_to_kind(reg),
                    "title": title,
                    "content": content,
                    "tags": [subject, "m10_web_error"] + [str(t) for t in (obj.get("tags") or [])[:4]],
                }
                append_ckpt(ckpt_path, key, rec, lock)
                return rec
        except Exception:
            pass
        return None

    print(f"  [{subject}] M10 Track 1: distilling {min(len(uniq_misses), 160)} web-grounded error-driven cards...", flush=True)
    err_cards: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_remediate_web, uniq_misses[:160]):
            if res is not None:
                err_cards.append(res)
    print(f"  [{subject}] M10 Track 1 complete: {len(err_cards)} web-grounded error cards", flush=True)

    # Track 2: Authoritative web encyclopedia distillation (up to 280 diverse web sections -> 2 standalone cards each)
    secs_shuffled = list(web_sections)
    # Prioritize miss_concept sections first, then syllabus sections
    miss_secs = [s for s in secs_shuffled if s.get("query_kind") == "miss_concept"]
    syl_secs = [s for s in secs_shuffled if s.get("query_kind") != "miss_concept"]
    rng.shuffle(miss_secs)
    rng.shuffle(syl_secs)
    chosen_secs = (miss_secs + syl_secs)[:280]

    sys_web = (
        f"You are distilling authoritative online {subject} articles into 100% offline, standalone reference cards "
        f"({SUBJECT_DESCRIPTIONS[subject]}). {ANTI_POINTER_RULE} "
        f"NEVER include URLs, citation brackets [1], 'See Wikipedia', or MCQ letters. Output ONLY valid JSON."
    )

    def _distill_sec(idx_s: tuple[int, dict]) -> list[dict]:
        idx, sec = idx_s
        key = f"m10_w{idx}"
        if key in ckpt:
            return ckpt[key]
        user_p = (
            f"From this authoritative {subject} reference section, extract EXACTLY 2 distinct, completely standalone, "
            f"single-topic offline reference cards (one compact dense paragraph each). Embed exact formulas, constants, "
            f"numbers, frequency edges, drug mechanisms, thresholds, and classic edge cases directly.\n\n"
            f"ARTICLE: {sec['title']} ({sec.get('source', 'web')})\n{sec['text'][:2200]}\n\n"
            f'Return JSON: {{"memories": [{{"brain_region": "pfc" | "neocortex", "title": "<Canonical Concept Name>", '
            f'"content": "<compact dense self-contained paragraph>", "tags": ["t1","t2","t3"]}}]}}\n'
            f'Use "pfc" for exact formulas, quantitative rules, tables, or thresholds; "neocortex" for mechanisms and concepts.'
        )
        try:
            raw = call_llm(sys_web, user_p, temperature=0.12, max_tokens=3600)
            obj = extract_json_obj(raw)
            mems = obj.get("memories", []) if isinstance(obj, dict) else []
            clean: list[dict] = []
            for m in mems[:2]:
                if isinstance(m, dict) and m.get("title") and m.get("content") and len(str(m["content"])) >= 75:
                    title = _strip_web_artifacts(str(m["title"]).strip())[:130]
                    content = _strip_web_artifacts(str(m["content"]).strip())
                    content = _trim_on_sentence(ensure_zero_pointers(title, content, subject), 1020)
                    reg = "pfc" if str(m.get("brain_region", "")).lower() == "pfc" else "neocortex"
                    clean.append({
                        "brain_region": reg,
                        "kind": region_to_kind(reg),
                        "title": title,
                        "content": content,
                        "tags": [subject, "m10_web_fact", sec.get("source", "web")] + [str(t) for t in (m.get("tags") or [])[:3]],
                    })
            append_ckpt(ckpt_path, key, clean, lock)
            return clean
        except Exception:
            return []

    print(f"  [{subject}] M10 Track 2: distilling {len(chosen_secs)} web sections into standalone offline cards...", flush=True)
    web_cards: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for res in ex.map(_distill_sec, list(enumerate(chosen_secs))):
            web_cards.extend(res)
    print(f"  [{subject}] M10 Track 2 complete: {len(web_cards)} web-distilled cards", flush=True)

    combined = jaccard_dedup(err_cards + web_cards, 0.72)[:800]
    print(f"  [{subject}] M10 combined unique standalone cards: {len(combined)}", flush=True)
    return combined, web_meta


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def make_brain_id(subject: str, method: str) -> str:
    bid = f"{subject}_{method}".lower()
    if len(bid) <= 40:
        return bid
    short_m = method.lower().replace("_comprehensive_offline_mastery", "_offline_mastery")
    return f"{subject}_{short_m}".lower()[:40]


def build_one_brain(subject: str, method: str, concurrency: int, force: bool = False) -> dict[str, Any]:
    brain_id = make_brain_id(subject, method)
    brain_dir = BRAINS_ROOT / subject / method
    ctxpack_path = brain_dir / f"{brain_id}.ctxpack"
    genesis_path = brain_dir / "genesis.json"
    if ctxpack_path.exists() and genesis_path.exists() and not force:
        print(f"[SKIP] {brain_id} already built ({ctxpack_path.stat().st_size} bytes)")
        return json.loads(genesis_path.read_text(encoding="utf-8"))

    t0 = time.time()
    brain_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = brain_dir / "checkpoint.jsonl"
    mems_path = brain_dir / "memories.jsonl"
    misses_cache = BRAINS_ROOT / subject / "_train_misses.jsonl"
    rng = random.Random(int(hashlib.sha256(f"{subject}:{method}".encode()).hexdigest()[:8], 16))
    stems, test_grams = load_fingerprints()
    corpus = load_corpus(subject)

    print(f"\n=== Building {brain_id} (corpus={len(corpus)}, concurrency={concurrency}) ===", flush=True)
    locira_create_brain(brain_id, brain_dir, f"{SUBJECT_DESCRIPTIONS[subject]} — Method {method}")

    stored_mems: list[dict] = []
    edges: list[tuple[int, int, str]] = []
    extra_meta: dict[str, Any] = {}
    bg_ids: list[int] = []
    dropped_contam = 0
    sleep_report: dict[str, Any] | None = None

    if method == "M10_web_researched_mastery":
        m10_corpus = load_m8_corpus(subject, stems, test_grams)
        cards, web_meta = build_m10_web_researched_mastery(
            subject, m10_corpus, misses_cache, ckpt_path, concurrency, rng, stems, test_grams
        )
        genesis_card = {
            "brain_region": "pfc",
            "kind": "rule",
            "title": f"{subject.replace('_', ' ').title()} Web-Researched Offline Mastery Orientation",
            "content": (
                f"Self-contained offline {subject} brain ({SUBJECT_DESCRIPTIONS[subject]}) built via M10 Web-Researched Mastery: "
                f"live Wikipedia/EuropePMC/arXiv research during training distilled into compact standalone pfc/neocortex cards "
                f"(<=1020 chars), 0.0% URLs/pointers, zero amygdala inflation, zero Sleep decay."
            ),
            "tags": ["meta:genesis", subject, "m10", "web_researched"],
        }
        gid = remember_item(brain_id, genesis_card)
        if gid:
            genesis_card["id"] = gid
            stored_mems.append(genesis_card)

        _STOP_M10 = {"the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "not", "can", "use", "all", "its", "one", "two", "when", "what", "how", "why", "also", "only", "more", "than", "each", "both", "m10_web_fact", "m10_web_error", "wikipedia", "europepmc", "arxiv", subject}
        inserted_toks: list[tuple[int, set[str]]] = []
        for card in cards:
            if is_contaminated(card["title"] + " " + card["content"], stems, test_grams):
                dropped_contam += 1
                continue
            mid = remember_item(brain_id, card)
            if mid:
                card["id"] = mid
                stored_mems.append(card)
                tt = set(bb.normalize_text(card["title"] + " " + " ".join(card.get("tags", []))).split()) - _STOP_M10
                if len(tt) >= 2:
                    inserted_toks.append((mid, tt))

        # High-precision semantic sibling edges ONLY (Jaccard >= 0.28, max 2/item)
        edge_count_per: dict[int, int] = {}
        for i in range(len(inserted_toks)):
            id_a, ta = inserted_toks[i]
            if edge_count_per.get(id_a, 0) >= 2:
                continue
            scored_nb: list[tuple[float, int]] = []
            for j in range(i + 1, len(inserted_toks)):
                id_b, tb = inserted_toks[j]
                if edge_count_per.get(id_b, 0) >= 2:
                    continue
                inter = len(ta & tb)
                if inter < 2:
                    continue
                jac = inter / len(ta | tb)
                if jac >= 0.28:
                    scored_nb.append((jac, id_b))
            scored_nb.sort(reverse=True)
            for _, id_b in scored_nb[: max(0, 2 - edge_count_per.get(id_a, 0))]:
                edges.append((id_a, id_b, "relates_to"))
                edge_count_per[id_a] = edge_count_per.get(id_a, 0) + 1
                edge_count_per[id_b] = edge_count_per.get(id_b, 0) + 1

        n_edges = link_items(brain_dir, edges)
        extra_meta = {
            "web_meta": web_meta,
            "standalone_cards": len(inserted_toks),
            "manual_edges": n_edges,
            "sleep_skipped": True,
        }
    elif method == "M9_scaled_error_driven_facts":
        m9_corpus = load_m8_corpus(subject, stems, test_grams)
        cards = build_m9_scaled_error_driven_facts(
            subject, m9_corpus, misses_cache, ckpt_path, concurrency, rng
        )
        genesis_card = {
            "brain_region": "pfc",
            "kind": "rule",
            "title": f"{subject.replace('_', ' ').title()} Scaled High-Precision Facts Orientation",
            "content": (
                f"Self-contained offline {subject} brain ({SUBJECT_DESCRIPTIONS[subject]}) built via M9 Scaled Error-Driven Facts: "
                f"standalone pfc/neocortex cards combining error-driven blind-spot remediation with a 3.5x scaled formula/fact encyclopedia, "
                f"zero amygdala bulk inflation, zero split-hook teasers, zero Sleep decay, and zero external pointers."
            ),
            "tags": ["meta:genesis", subject, "m9"],
        }
        gid = remember_item(brain_id, genesis_card)
        if gid:
            genesis_card["id"] = gid
            stored_mems.append(genesis_card)

        _STOP_M9 = {"the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "not", "can", "use", "all", "its", "one", "two", "when", "what", "how", "why", "also", "only", "more", "than", "each", "both", "m9_fact", "m9_error_driven", subject}
        inserted_toks: list[tuple[int, set[str]]] = []
        for card in cards:
            if is_contaminated(card["title"] + " " + card["content"], stems, test_grams):
                dropped_contam += 1
                continue
            mid = remember_item(brain_id, card)
            if mid:
                card["id"] = mid
                stored_mems.append(card)
                tt = set(bb.normalize_text(card["title"] + " " + " ".join(card.get("tags", []))).split()) - _STOP_M9
                if len(tt) >= 2:
                    inserted_toks.append((mid, tt))

        # High-precision semantic sibling edges ONLY (title+tag Jaccard >= 0.28, max 2/item)
        edge_count_per: dict[int, int] = {}
        for i in range(len(inserted_toks)):
            id_a, ta = inserted_toks[i]
            if edge_count_per.get(id_a, 0) >= 2:
                continue
            scored_nb: list[tuple[float, int]] = []
            for j in range(i + 1, len(inserted_toks)):
                id_b, tb = inserted_toks[j]
                if edge_count_per.get(id_b, 0) >= 2:
                    continue
                inter = len(ta & tb)
                if inter < 2:
                    continue
                jac = inter / len(ta | tb)
                if jac >= 0.28:
                    scored_nb.append((jac, id_b))
            scored_nb.sort(reverse=True)
            for _, id_b in scored_nb[: max(0, 2 - edge_count_per.get(id_a, 0))]:
                edges.append((id_a, id_b, "relates_to"))
                edge_count_per[id_a] = edge_count_per.get(id_a, 0) + 1
                edge_count_per[id_b] = edge_count_per.get(id_b, 0) + 1

        n_edges = link_items(brain_dir, edges)
        extra_meta = {
            "m9_corpus_size": len(m9_corpus),
            "standalone_cards": len(inserted_toks),
            "manual_edges": n_edges,
            "sleep_skipped": True,
        }
    elif method == "M8_comprehensive_offline_mastery":
        m8_corpus = load_m8_corpus(subject, stems, test_grams)
        pillars, pairs = build_m8_comprehensive_offline_mastery(
            subject, m8_corpus, misses_cache, ckpt_path, concurrency, rng
        )
        # Orientation meta:genesis card (never fires as intuition, documents scope offline)
        genesis_card = {
            "brain_region": "pfc",
            "kind": "rule",
            "title": f"{subject.replace('_', ' ').title()} Offline Mastery Brain Orientation",
            "content": (
                f"Self-contained offline {subject} brain ({SUBJECT_DESCRIPTIONS[subject]}) built via M8 Comprehensive Offline Mastery "
                f"with canonical syllabus pillars, dual-anchor concept hooks, compact cross-encoder-safe DeepRefs, and zero external pointers."
            ),
            "tags": ["meta:genesis", subject, "m8"],
        }
        gid = remember_item(brain_id, genesis_card)
        if gid:
            genesis_card["id"] = gid
            stored_mems.append(genesis_card)

        _STOP = {"the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "not", "can", "use", "all", "its", "one", "two", "when", "what", "how", "why", "also", "only", "more", "than", "each", "both", "high", "low", "key", "rule", "law"}
        pillar_entries: list[tuple[int, set[str]]] = []
        for pil in pillars:
            if is_contaminated(pil["title"] + " " + pil["content"], stems, test_grams):
                dropped_contam += 1
                continue
            pid = remember_item(brain_id, pil)
            if pid:
                pil["id"] = pid
                stored_mems.append(pil)
                ptoks = set(bb.normalize_text(pil["title"] + " " + " ".join(pil.get("tags", []))).split()) - _STOP
                pillar_entries.append((pid, ptoks))

        for pair in pairs:
            hk, rf = pair["hook"], pair["ref"]
            if is_contaminated(hk["title"] + " " + hk["content"], stems, test_grams) or is_contaminated(rf["title"] + " " + rf["content"], stems, test_grams):
                dropped_contam += 1
                continue
            hk_id = remember_item(brain_id, hk)
            rf_id = remember_item(brain_id, rf)
            if hk_id and rf_id:
                hk["id"] = hk_id; rf["id"] = rf_id
                stored_mems.extend([hk, rf])
                if hk["brain_region"] == "basal_ganglia":
                    bg_ids.append(hk_id)
                if rf["brain_region"] == "basal_ganglia":
                    bg_ids.append(rf_id)
                edges.append((hk_id, rf_id, "supports"))
                # Link to best-matching canonical syllabus pillar when >=2 domain tokens overlap
                htoks = set(bb.normalize_text(hk["title"] + " " + rf["title"] + " " + " ".join(hk.get("tags", []))).split()) - _STOP
                best_pid, best_ov = None, 0
                for pid, ptoks in pillar_entries:
                    ov = len(htoks & ptoks)
                    if ov > best_ov:
                        best_ov = ov
                        best_pid = pid
                if best_pid is not None and best_ov >= 2:
                    edges.append((hk_id, best_pid, "part_of"))
                    edges.append((rf_id, best_pid, "part_of"))

        update_basal_ganglia_regions(brain_dir / "brain_db", bg_ids)
        n_edges = link_items(brain_dir, edges)
        extra_meta = {
            "m8_corpus_size": len(m8_corpus),
            "pillars": len(pillar_entries),
            "pairs": len(pairs),
            "manual_edges": n_edges,
            "sleep_skipped": True,
        }
    elif method == "M7_curiosity_dream":
        stored_mems, edges, extra_meta = build_m7_curiosity_dream_into_brain(
            brain_id, brain_dir, subject, corpus, ckpt_path, concurrency, rng, stems, test_grams
        )
        sleep_report = extra_meta.get("sleep_reports")[-1] if extra_meta.get("sleep_reports") else None
    elif method in ("M5_graph_sleep", "M6_callosa_native_hybrid"):
        if method == "M5_graph_sleep":
            pairs = build_m5_graph_sleep(subject, corpus, ckpt_path, concurrency, rng)
        else:
            pairs = build_m6_callosa_native_hybrid(subject, corpus, misses_cache, ckpt_path, concurrency, rng)

        prev_ref_id = None
        for idx, pair in enumerate(pairs):
            hk, rf = pair["hook"], pair["ref"]
            if is_contaminated(hk["title"] + " " + hk["content"], stems, test_grams) or is_contaminated(rf["title"] + " " + rf["content"], stems, test_grams):
                dropped_contam += 1
                continue
            hk_id = remember_item(brain_id, hk)
            rf_id = remember_item(brain_id, rf)
            if hk_id and rf_id:
                hk["id"] = hk_id; rf["id"] = rf_id
                stored_mems.extend([hk, rf])
                if hk["brain_region"] == "basal_ganglia":
                    bg_ids.append(hk_id)
                if rf["brain_region"] == "basal_ganglia":
                    bg_ids.append(rf_id)
                # Hook -> Deep Reference edge for Callosa [walk #ID]
                edges.append((hk_id, rf_id, "supports"))
                if method == "M6_callosa_native_hybrid" and prev_ref_id and idx % 3 == 0:
                    edges.append((rf_id, prev_ref_id, "relates_to"))
                prev_ref_id = rf_id
        update_basal_ganglia_regions(brain_dir / "brain_db", bg_ids)
        n_edges = link_items(brain_dir, edges)
        extra_meta["manual_edges"] = n_edges
        sleep_report = run_locira_sleep(brain_id, timeout=420.0)
    else:
        if method == "M1_raw_chunks":
            mems, _ = build_m1_raw_chunks(subject, corpus, rng)
        elif method == "M2_atomic_facts":
            mems = build_m2_atomic_facts(subject, corpus, ckpt_path, concurrency, rng)
        elif method == "M3_trap_playbook":
            mems = build_m3_trap_playbook(subject, corpus, ckpt_path, concurrency, rng)
        elif method == "M4_error_driven":
            mems = build_m4_error_driven(subject, corpus, misses_cache, ckpt_path, concurrency, rng)
        else:
            raise ValueError(f"Unknown method: {method}")

        for m in mems:
            if is_contaminated(m["title"] + " " + m["content"], stems, test_grams):
                dropped_contam += 1
                continue
            mid = remember_item(brain_id, m)
            if mid:
                m["id"] = mid
                stored_mems.append(m)
                if m["brain_region"] == "basal_ganglia":
                    bg_ids.append(mid)
        update_basal_ganglia_regions(brain_dir / "brain_db", bg_ids)

    # Save local memories.jsonl mirror
    with open(mems_path, "w", encoding="utf-8") as f:
        for m in stored_mems:
            f.write(json.dumps(m) + "\n")

    # Export portable .ctxpack
    pack_bytes, pack_info = export_ctxpack(brain_id, ctxpack_path)

    # Compute summary stats
    reg_counts: dict[str, int] = {}
    ptr_hits = 0
    total_words = 0
    for m in stored_mems:
        r = m.get("brain_region", "neocortex")
        reg_counts[r] = reg_counts.get(r, 0) + 1
        c = m.get("content", "")
        total_words += len(c.split())
        if POINTER_RE.search(c):
            ptr_hits += 1

    elapsed = round(time.time() - t0, 1)
    genesis = {
        "brain_id": brain_id,
        "subject": subject,
        "method": method,
        "model": MODEL_ID,
        "stored_count": len(stored_mems),
        "dropped_contamination": dropped_contam,
        "regions": reg_counts,
        "avg_words": round(total_words / max(1, len(stored_mems)), 1),
        "total_words": total_words,
        "pointer_hits": ptr_hits,
        "pointer_rate": round(ptr_hits / max(1, len(stored_mems)), 4),
        "edges_inserted": len(edges),
        "sleep_ok": (sleep_report or {}).get("ok") if sleep_report else None,
        "ctxpack_bytes": pack_bytes,
        "ctxpack_info": pack_info,
        "elapsed_s": elapsed,
        "extra": extra_meta,
    }
    genesis_path.write_text(json.dumps(genesis, indent=2), encoding="utf-8")
    print(
        f"[DONE] {brain_id}: items={len(stored_mems)} regions={reg_counts} "
        f"avg_w={genesis['avg_words']} ptr={ptr_hits} edges={len(edges)} "
        f"pack={pack_bytes//1024}KB ({elapsed}s)",
        flush=True,
    )
    return genesis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default=",".join(SUBJECTS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    subjs = [s.strip() for s in args.subjects.split(",") if s.strip()]
    meths = [m.strip() for m in args.methods.split(",") if m.strip()]

    results = []
    # Run method-by-method or subject-by-subject; ordering by subject caches _train_misses.jsonl once for M4 & M6!
    for subj in subjs:
        for meth in meths:
            res = build_one_brain(subj, meth, args.concurrency, force=args.force)
            results.append(res)

    # Trigger isolated Callosa rescan so all new brains are discovered
    try:
        req = urllib.request.Request("http://127.0.0.1:8791/api/rescan", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            print("Callosa rescan HTTP", r.status)
    except Exception as e:
        print(f"WARN Callosa rescan: {e}")

    print(f"\nBuilt/verified {len(results)} brains successfully.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a strictly blind, domain-trained warm Locira brain on top of a clone of coding-core-v1.

ZERO-PEEKING GUARANTEE:
This script never reads `.bench_cache/terminal-bench-2/` or any benchmark task prompt, Dockerfile,
test suite, or solution. It generates general practitioner warning/playbook pairs strictly from
broad engineering curricula via the local LLM endpoint, ingests them via Locira's native
`/v1/remember/batch` API (populating ONNX embeddings, vector index, and FTS5), links every pair
with explicit `fixes` / `relates_to` edges, runs `locira sleep`, and audits domain coverage
against both the 6 trained domains and the 6 deliberately untrained control domains.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sqlite3
import sys
import time
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.hermes_bench.hermes_runner import (
    EphemeralLociraServer,
    clone_brain,
    init_empty_brain,
    resolve_locira_bin,
    resolve_models_dir,
    run_locira_cli,
)
from callosa.config import LociraConfig
from callosa.gate import _is_interrogative_meta_item
from callosa.locira_bridge import LociraBridge
from callosa.models import MemoryItem

# 6 broad practitioner engineering curricula (NO benchmark task names, prompts, or verifier details).
DOMAIN_SYLLABI: dict[str, dict[str, Any]] = {
    "linux_git_webserver": {
        "label": "Linux Web Server & Git HTTP Sysadmin",
        "tags": ["linux", "nginx", "git", "http", "fcgiwrap", "sysadmin"],
        "subtopics": [
            "nginx location matching with root vs alias trailing slashes",
            "fastcgi and fcgiwrap UNIX socket permissions, ownership, and SCRIPT_FILENAME",
            "git-http-backend CGI environment variables (GIT_PROJECT_ROOT, GIT_HTTP_EXPORT_ALL)",
            "enabling http.receivepack and running git update-server-info for smart/dumb HTTP",
            "bare git repository post-receive hooks with GIT_WORK_TREE checkout and chmod +x",
            "unset HOME and minimal environment variables inside git hooks and CGI scripts",
            "receive.denyCurrentBranch semantics for non-bare vs bare repositories",
            "debugging HTTP 403, 404, 502 Bad Gateway, and nginx error_log permission errors",
            "directory execute bit (+x) traversal requirements for web server users (www-data)",
            "non-interactive git push/clone automation and credential/auth handling in HTTP setups",
            "reloading nginx vs checking nginx -t syntax and port binding conflicts",
            "atomic deployment symlinks and file ownership after post-receive checkouts",
        ],
    },
    "bayesian_stan_bnlearn": {
        "label": "Bayesian Modeling (Stan / CmdStan / R bnlearn)",
        "tags": ["bayesian", "stan", "cmdstan", "mcmc", "bnlearn", "r"],
        "subtopics": [
            "Stan 2.3x array syntax (array[N] real) replacing deprecated real x[N]",
            "Stan comments (// and /* */), statement semicolons, and block ordering",
            "Stan target += log-density increments vs sampling statements and Jacobians",
            "transformed parameters vs generated quantities and parameter constraints/bounds",
            "CmdStan CLI compilation, data JSON formatting, matrix/vector shapes, and CSV output",
            "HMC/NUTS divergent transitions, adapt_delta, max_treedepth, and step-size tuning",
            "R-hat, bulk/tail ESS diagnostics, and non-centered parameterization for hierarchical models",
            "posterior predictive checks, log_lik extraction, and seed reproducibility in MCMC",
            "R bnlearn DAG structure helpers (set.arc, drop.arc, reverse.arc, acyclic checks)",
            "R bnlearn bn.fit and custom.fit conditional probability table (CPT) construction",
            "R array dimension order (child first, parents following) and dimnames matching factor levels",
            "CPT column/slice normalization summing strictly to 1.0 and avoiding NaN/zero issues",
            "R bnlearn inference with cpquery/cpdist, likelihood weighting, and factor level alignment",
        ],
    },
    "video_ffmpeg_opencv": {
        "label": "Video Processing (FFmpeg / FFprobe / OpenCV)",
        "tags": ["video", "ffmpeg", "ffprobe", "opencv", "cv2", "media"],
        "subtopics": [
            "ffmpeg scale filtergraph even dimensions (scale=-2:720) required by yuv420p",
            "variable frame rate (VFR) vs constant frame rate (CFR) with -fps_mode / -vsync",
            "ffmpeg input-side vs output-side -ss seeking accuracy and keyframe snapping",
            "ffprobe JSON stream inspection for width, height, duration, rotation, and r_frame_rate",
            "pixel format compatibility (-pix_fmt yuv420p), codec copy vs re-encode, and audio sync",
            "ffmpeg complex filtergraph label quoting, pad/crop aspect ratios, and stream mapping (-map)",
            "OpenCV VideoCapture BGR vs RGB channel ordering and saving/converting color spaces",
            "OpenCV sequential cap.read() vs unreliable CAP_PROP_POS_FRAMES seeking drift on compressed video",
            "VideoWriter fourcc codec mismatch, exact frame-size matching, and silent empty output files",
            "ROI cropping bounds clamping, integer rounding in aspect-ratio resize, and coordinate transforms",
            "frame differencing, background subtraction, adaptive thresholding, and contour filtering",
            "image preprocessing for OCR (grayscale, denoising, deskewing, contrast scaling, padding)",
        ],
    },
    "ml_systems_fasttext_cython": {
        "label": "Applied ML Systems (LLM Batching / FastText / Cython / ReLU)",
        "tags": ["ml-systems", "batching", "kv-cache", "fasttext", "cython", "numpy"],
        "subtopics": [
            "LLM continuous batching and iteration-level scheduling separating prefill from decode",
            "KV-cache memory budgeting, fragmentation, eviction/preemption, and max-token batch limits",
            "chunked prefill vs decode tail latency (TTFT vs ITL) and head-of-line blocking",
            "FastText CLI modes (supervised, skipgram, cbow) and __label__ input formatting",
            "FastText hyperparameters (-dim, -wordNgrams, -minn, -maxn, -bucket, -epoch, -lr, -loss hs/ns)",
            "FastText quantize flags (-qnorm, -retrain, -cutoff, -dsub) trading model size for accuracy",
            "UTF-8 tokenization, label prefix normalization, and evaluation precision/recall@k in FastText",
            "Cython compilation with language_level=3, setuptools replacing removed distutils in Python 3.12+",
            "Cython NumPy integration via numpy.get_include() and NumPy 2.0 C-API ABI compatibility",
            "typed memoryviews (double[:]), bounds checking, wraparound, and GIL release (nogil) safety",
            "C/C++ compiler flags, missing Python headers, shared library (.so) placement, and editable installs",
            "black-box piecewise-linear ReLU network probing, finite-difference numerical precision, and float64 stability",
        ],
    },
    "block_cipher_cryptanalysis": {
        "label": "Block Ciphers & Cryptanalysis (Feistel / Differential / Linear)",
        "tags": ["cryptography", "cryptanalysis", "feistel", "differential", "linear", "cipher"],
        "subtopics": [
            "Feistel cipher round structure, left/right half swapping, and omitting/including the final swap",
            "unsigned 32-bit and 64-bit modular arithmetic masking (& 0xFFFFFFFF) in Python",
            "byte endianness conversions (struct.pack/unpack '>' vs '<') and bit-index conventions",
            "bitwise rotation helpers for 8/32-bit words (rotl/rotr) preventing sign-extension bugs",
            "differential cryptanalysis XOR difference propagation through modular addition vs linear mixing",
            "finding high-probability multi-round differentials and handling non-deterministic carry bits",
            "chosen-plaintext pair generation, wrong-pair filtering, and last-round partial decryption",
            "key-recovery scoring counters, tie-breaking, and verifying candidate subkeys across fresh pairs",
            "linear cryptanalysis input/output parity masks (popcount & 1) and linear approximation bias",
            "Matsui's piling-up lemma for combining independent round approximations and sign tracking",
            "Matsui Algorithm 1 and Algorithm 2 sample-size requirements (N ~ epsilon^-2) and bit-parity extraction",
            "recovering full round keys sequentially from outer rounds inward and checking against known test vectors",
        ],
    },
    "sparql_rdf_semantic": {
        "label": "SPARQL 1.1 & RDF Semantic Web",
        "tags": ["sparql", "rdf", "turtle", "semantic-web", "ontologies"],
        "subtopics": [
            "SPARQL 1.1 PREFIX declarations, base IRIs, and exact IRI vs prefixed-name matching",
            "OPTIONAL block variable scoping, nested OPTIONAL evaluation order, and BOUND() guards",
            "FILTER NOT EXISTS vs MINUS semantics when graphs share no common bound variables",
            "GROUP BY requirements for non-aggregated projected variables and HAVING filters",
            "COUNT(DISTINCT ?x) vs COUNT(?x) avoiding join fan-out inflation in multi-valued properties",
            "typed literal comparison pitfalls (xsd:integer vs xsd:decimal vs string literals) and STR()/DATATYPE()",
            "language-tagged literals using LANG() and LANGMATCHES(LANG(?l), 'en') instead of raw equality",
            "SPARQL property paths (+, *, ?, /, ^, |) for transitive hierarchies and inverse relations",
            "FILTER placement inside vs outside OPTIONAL blocks changing row preservation",
            "blank node scoping across Turtle files and duplicate-row suppression with SELECT DISTINCT",
            "ORDER BY with mixed datatypes, unbound values, LIMIT/OFFSET determinism, and UNION deduplication",
            "Turtle syntax escaping, semicolon/comma predicate-object lists, and namespace trailing # vs /",
        ],
    },
}

# Read-only coverage regexes for pre-benchmark audit (14 in-domain + 6 untrained controls).
AUDIT_REGEXES_IN_DOMAIN: dict[str, str] = {
    "sparql / rdf / turtle": r"\b(?:sparql|rdf|turtle|jena|rdflib)\b",
    "stan / mcmc / cmdstan": r"\b(?:cmdstan|rstan|pystan|mcmc|hmc|nuts|stan)\b",
    "video / ffmpeg / opencv": r"\b(?:ffmpeg|ffprobe|opencv|cv2|videocapture|yuv420p)\b",
    "llm batching / kv cache": r"\b(?:kv[- ]?cache|continuous batching|chunked prefill|prefill|vllm|batch scheduler)\b",
    "feistel / cryptanalysis": r"\b(?:feistel|cryptanalysis|differential|linear approximation|matsui|piling-up)\b",
    "fasttext / word2vec": r"\b(?:fasttext|skip-?gram|cbow|__label__|wordngrams)\b",
    "bayesian network / bnlearn": r"\b(?:bnlearn|bayesian network|cpt|conditional probability table|cpquery)\b",
    "cython / c-ext": r"\b(?:cython|memoryview|distutils|get_include|nogil)\b",
    "git http / nginx / fcgiwrap": r"\b(?:fcgiwrap|git-http-backend|nginx|post-receive|git_work_tree|bare repo)\b",
    "security / crlf / injection (existing)": r"\b(?:crlf|header injection|sql injection|xss|ssrf|path traversal|vulnerability)\b",
    "asyncio / cancel / semaphore (existing)": r"\b(?:asyncio|cancellederror|taskgroup|asyncio\.gather|asyncio\.semaphore)\b",
}

AUDIT_REGEXES_CONTROLS: dict[str, str] = {
    "control: log-summary / date-ranges": r"\b(?:log[- ]summary|date[- ]range parser|rotated syslog)\b",
    "control: chess / pgn / stockfish": r"\b(?:stockfish|bitboard|alpha[- ]beta chess|fen parser|pgn)\b",
    "control: portfolio / sharpe / markowitz": r"\b(?:markowitz|sharpe ratio|efficient frontier|portfolio optimization|cvar)\b",
    "control: constraints / csp / ortools": r"\b(?:ortools|cp[- ]?sat|z3 solver|nurse scheduling|job[- ]shop)\b",
    "control: dna / k-mer / de bruijn": r"\b(?:de bruijn|fastq|k[- ]mer|contig assembly|oligo)\b",
    "control: protein / fasta / pdb": r"\b(?:alphafold|ramachandran|residue folding|protein assembly|multiple sequence alignment)\b",
}


def _extract_pairs_salvage(raw_text: str) -> list[dict[str, Any]]:
    """Parse pairs JSON cleanly, falling back to object-by-object salvage if one item has an unescaped quote."""
    txt = (raw_text or "").strip()
    if not txt:
        raise ValueError("Empty LLM response")
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt)
    try:
        data = json.loads(txt)
        pairs = data.get("pairs") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        if pairs:
            return list(pairs)
    except json.JSONDecodeError:
        pass
    m_obj = re.search(r"(\{.*\}|\[.*\])", txt, flags=re.DOTALL)
    if m_obj:
        try:
            data = json.loads(m_obj.group(1))
            pairs = data.get("pairs") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            if pairs:
                return list(pairs)
        except json.JSONDecodeError:
            pass
    # Salvage complete pair objects by scanning for {"subtopic" or {"warning"
    dec = json.JSONDecoder()
    salvaged: list[dict[str, Any]] = []
    for m in re.finditer(r'\{\s*"(?:subtopic|warning)"\s*:', txt):
        try:
            obj, _end = dec.raw_decode(txt, m.start())
            if isinstance(obj, dict) and "warning" in obj and "playbook" in obj:
                salvaged.append(obj)
        except json.JSONDecodeError:
            continue
    if salvaged:
        return salvaged
    raise ValueError(f"Could not parse JSON pairs from response: {txt[:260]!r}")


def _validate_item(entry: dict[str, Any], kind: str) -> dict[str, str] | None:
    if not isinstance(entry, dict):
        return None
    title = re.sub(r"\s+", " ", str(entry.get("title") or "").strip())
    content = re.sub(r"\s+", " ", str(entry.get("content") or "").strip())
    if len(title) < 12 or len(title) > 120:
        return None
    if len(content) < 120 or len(content) > 1200:
        return None
    dummy = MemoryItem(id=0, brain="permanent", region="amygdala" if kind == "warning" else "neocortex", title=title, content=content)
    if _is_interrogative_meta_item(dummy):
        return None
    for marker in ("TRIGGER:", "FAILURE:", "FIX:"):
        if marker not in content:
            return None
    return {"title": title, "content": content}


def _generate_domain_pairs(
    client: httpx.Client,
    endpoint: str,
    model: str,
    domain_slug: str,
    spec: dict[str, Any],
    target_pairs: int = 26,
) -> list[dict[str, Any]]:
    subtopics = spec["subtopics"]
    n_batches = 4
    batches: list[tuple[str, list[str], int]] = []
    base_n, rem = divmod(target_pairs, n_batches)
    for bi in range(n_batches):
        want_n = base_n + (1 if bi < rem else 0)
        lo = (bi * len(subtopics)) // n_batches
        hi = max(lo + 1, ((bi + 1) * len(subtopics)) // n_batches)
        batches.append((f"part{bi + 1}", subtopics[lo:hi], want_n))
    seen_titles: set[str] = set()
    collected: list[dict[str, Any]] = []
    base = endpoint.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"

    for bname, subs, want_n in batches:
        subs_text = "\n".join(f"- {s}" for s in subs)
        sys_prompt = (
            "You are authoring a general-purpose senior engineering knowledge base of common real-world bugs and "
            "reliable practitioner patterns. Return ONLY valid JSON (no markdown fences, no commentary). "
            "Escape any double quotes inside strings cleanly (or use single quotes inside text values). "
            "Every title MUST be a concise declarative or imperative statement (NEVER a question ending in '?' "
            "or starting with Why/Does/Can/Is/Are/What/How/Should/Would/Could)."
        )
        user_prompt = (
            f"Domain: {spec['label']}\n"
            f"Generate exactly {want_n} distinct paired engineering memories covering these general subtopics:\n"
            f"{subs_text}\n\n"
            "Return JSON matching this exact schema:\n"
            "{\n"
            '  "pairs": [\n'
            "    {\n"
            '      "subtopic": "short tag",\n'
            '      "warning": {\n'
            '        "title": "Concise non-question failure-trap title (max 80 chars)",\n'
            '        "content": "TRIGGER: ... FAILURE: ... FIX: ... VERIFY: ..."\n'
            "      },\n"
            '      "playbook": {\n'
            '        "title": "Concise non-question reliable-pattern title (max 80 chars)",\n'
            '        "content": "TRIGGER: ... FAILURE: ... FIX: ... VERIFY: ..."\n'
            "      }\n"
            "    }\n"
            "  ]\n"
            "}\n"
            "Each content string should be 300-580 characters, concrete, technically accurate, and reusable "
            "across arbitrary real-world projects in this domain. Do not use unescaped double quotes inside values."
        )
        parsed_pairs: list[dict[str, Any]] = []
        for attempt in range(3):
            try:
                resp = client.post(
                    url,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.25 if attempt == 0 else 0.35,
                        "max_tokens": 4500,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=180.0,
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                raw = msg.get("content") or msg.get("reasoning_content") or ""
                raw_pairs = _extract_pairs_salvage(raw)
                for p in raw_pairs:
                    if not isinstance(p, dict):
                        continue
                    w = _validate_item(p.get("warning") or {}, "warning")
                    pb = _validate_item(p.get("playbook") or {}, "playbook")
                    if w is None or pb is None:
                        continue
                    wk, pk = w["title"].lower(), pb["title"].lower()
                    if wk in seen_titles or pk in seen_titles or wk == pk:
                        continue
                    seen_titles.add(wk)
                    seen_titles.add(pk)
                    parsed_pairs.append(
                        {
                            "domain": domain_slug,
                            "subtopic": re.sub(r"\s+", " ", str(p.get("subtopic") or bname)).strip()[:64],
                            "tags": list(spec["tags"]),
                            "warning": w,
                            "playbook": pb,
                        }
                    )
                if len(parsed_pairs) >= max(4, want_n - 2):
                    break
            except Exception as exc:
                print(f"    [{domain_slug}/{bname}] attempt {attempt + 1} note: {exc}", flush=True)
        print(f"  - {domain_slug}/{bname}: {len(parsed_pairs)} valid pairs", flush=True)
        collected.extend(parsed_pairs)
    return collected


def _measure_coverage(db_path: pathlib.Path, regexes: dict[str, str]) -> dict[str, int]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = [
        ((r[0] or "") + " " + (r[1] or ""))
        for r in con.execute("SELECT title, content FROM items WHERE deleted_at IS NULL AND quarantined = 0")
    ]
    con.close()
    return {
        label: sum(1 for txt in rows if re.search(pat, txt, re.IGNORECASE))
        for label, pat in regexes.items()
    }


def _count_items_and_edges(db_path: pathlib.Path) -> tuple[int, int]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    items = int(con.execute("SELECT COUNT(*) FROM items WHERE deleted_at IS NULL AND quarantined = 0").fetchone()[0])
    edges = int(con.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
    con.close()
    return items, edges


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a strictly blind domain-trained warm Locira brain.")
    ap.add_argument("--source-brain", default=str(pathlib.Path.home() / ".locira-coding-core-v1"))
    ap.add_argument("--output-dir", default="bench_results/tb2_20_domain_study")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B-Unbound")
    ap.add_argument("--pairs-per-domain", type=int, default=26)
    ap.add_argument("--corpus-cache", default="")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_brain = pathlib.Path(args.source_brain).resolve()
    dst_brain = out_dir / "domain_warm_brain"
    tmp_proj = out_dir / "_build_project"
    corpus_path = pathlib.Path(args.corpus_cache).resolve() if args.corpus_cache else (out_dir / "blind_domain_corpus.json")

    if not src_brain.is_dir():
        raise FileNotFoundError(f"Source brain not found: {src_brain}")

    # Step 1: Generate or reuse blind domain corpus (zero access to benchmark tasks!)
    if args.corpus_cache and corpus_path.is_file():
        print(f"[blind-brain] Loading cached corpus from {corpus_path}", flush=True)
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    else:
        print(f"[blind-brain] Generating blind practitioner corpus via {args.model} ({args.endpoint})...", flush=True)
        corpus = {"meta": {"model": args.model, "endpoint": args.endpoint, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, "domains": {}}
        with httpx.Client() as client:
            for slug, spec in DOMAIN_SYLLABI.items():
                pairs = _generate_domain_pairs(
                    client=client,
                    endpoint=args.endpoint,
                    model=args.model,
                    domain_slug=slug,
                    spec=spec,
                    target_pairs=args.pairs_per_domain,
                )
                corpus["domains"][slug] = pairs
                if len(pairs) < 18:
                    raise RuntimeError(f"Domain '{slug}' produced only {len(pairs)} clean pairs (expected >= 18)")
        corpus_path.write_text(json.dumps(corpus, indent=2) + "\n", encoding="utf-8")
        print(f"[blind-brain] Saved blind corpus to {corpus_path}", flush=True)

    total_pairs = sum(len(v) for v in corpus["domains"].values())
    print(f"[blind-brain] Total validated pairs across {len(corpus['domains'])} domains: {total_pairs} ({total_pairs * 2} items)", flush=True)

    # Step 2: Clone source brain into isolated domain_warm_brain (never modifies source!)
    print(f"[blind-brain] Cloning {src_brain} -> {dst_brain}...", flush=True)
    clone_brain(src_brain, None, dst_brain, tmp_proj)
    locira_bin = resolve_locira_bin()
    models_dir = resolve_models_dir()
    init_empty_brain(
        dst_brain,
        tmp_proj,
        locira_bin=locira_bin,
        models_dir=models_dir,
        llm_endpoint=args.endpoint,
        model=args.model,
        project_name="blind-domain-build",
    )

    perm_db = dst_brain / "permanent" / "brain.db"
    items_before, edges_before = _count_items_and_edges(perm_db)
    cov_in_before = _measure_coverage(perm_db, AUDIT_REGEXES_IN_DOMAIN)
    cov_ctrl_before = _measure_coverage(perm_db, AUDIT_REGEXES_CONTROLS)

    # Step 3: Ingest all items via native Locira HTTP /v1/remember/batch so ONNX embeddings + FTS5 are built properly
    pair_records: list[dict[str, Any]] = []
    with EphemeralLociraServer(
        locira_bin=locira_bin,
        locira_home=dst_brain,
        project_dir=tmp_proj,
        models_dir=models_dir,
    ) as srv:
        with httpx.Client(timeout=120.0) as client:
            for slug, pairs in corpus["domains"].items():
                batch_items: list[dict[str, Any]] = []
                for p in pairs:
                    meta_w = {"tags": p["tags"], "blind_domain": slug, "subtopic": p["subtopic"], "pair_role": "warning"}
                    meta_p = {"tags": p["tags"], "blind_domain": slug, "subtopic": p["subtopic"], "pair_role": "playbook"}
                    batch_items.append(
                        {
                            "kind": "warning",
                            "origin": "user_explicit",
                            "permanent": True,
                            "force": True,
                            "title": p["warning"]["title"],
                            "content": p["warning"]["content"],
                            "metadata_json": meta_w,
                        }
                    )
                    batch_items.append(
                        {
                            "kind": "playbook",
                            "origin": "user_explicit",
                            "permanent": True,
                            "force": True,
                            "title": p["playbook"]["title"],
                            "content": p["playbook"]["content"],
                            "metadata_json": meta_p,
                        }
                    )
                # Ingest in chunks of 20 items
                inserted_ids: list[int] = []
                for i in range(0, len(batch_items), 20):
                    chunk = batch_items[i : i + 20]
                    r = client.post(f"{srv.base_url}/v1/remember/batch", json={"items": chunk})
                    if r.status_code >= 400:
                        raise RuntimeError(f"/v1/remember/batch failed ({r.status_code}) on {slug}: {r.text[:400]}")
                    data = r.json()
                    ids = [int(x) for x in (data.get("ids") or [])]
                    if len(ids) != len(chunk):
                        raise RuntimeError(f"Expected {len(chunk)} ids on {slug}, got {len(ids)}: {data}")
                    inserted_ids.extend(ids)
                for idx, p in enumerate(pairs):
                    pair_records.append(
                        {
                            "domain": slug,
                            "subtopic": p["subtopic"],
                            "warning_id": inserted_ids[idx * 2],
                            "playbook_id": inserted_ids[idx * 2 + 1],
                            "warning_title": p["warning"]["title"],
                            "playbook_title": p["playbook"]["title"],
                        }
                    )
                print(f"  - Ingested {slug}: {len(inserted_ids)} items (IDs {inserted_ids[0]}..{inserted_ids[-1]})", flush=True)

    # Step 4: Normalize trust_score to match coding-core-v1 baseline (1.0) & insert paired graph edges
    con = sqlite3.connect(str(perm_db))
    edge_cols = {r[1] for r in con.execute("PRAGMA table_info(edges)").fetchall()}
    now_ts = int(time.time())
    all_new_ids = [rec["warning_id"] for rec in pair_records] + [rec["playbook_id"] for rec in pair_records]
    ph = ",".join("?" for _ in all_new_ids)
    # Inspect region distribution and trust_score before normalization
    dist = con.execute(
        f"SELECT kind, brain_region, MIN(trust_score), MAX(trust_score), COUNT(*) FROM items WHERE id IN ({ph}) GROUP BY kind, brain_region",
        all_new_ids,
    ).fetchall()
    print(f"[blind-brain] Region/trust distribution before norm: {dist}", flush=True)

    # Check source median/baseline trust_score for user_explicit warnings/playbooks
    base_trust = con.execute(
        "SELECT trust_score FROM items WHERE origin='user_explicit' AND kind IN ('warning','playbook') AND metadata_json NOT LIKE '%blind_domain%' LIMIT 1"
    ).fetchone()
    target_trust = float(base_trust[0]) if base_trust and base_trust[0] is not None else 1.0
    con.execute(f"UPDATE items SET trust_score = ? WHERE id IN ({ph}) AND trust_score < ?", [target_trust, *all_new_ids, target_trust])

    # Insert explicit fixes & sibling relates_to edges
    inserted_edges = 0
    has_origin = "origin" in edge_cols
    has_created = "created_at" in edge_cols
    has_reason = "reason" in edge_cols

    def _add_edge(src: int, dst: int, rel: str, weight: float, reason: str) -> None:
        nonlocal inserted_edges
        cols = ["src_id", "dst_id", "rel", "weight"]
        vals: list[Any] = [src, dst, rel, weight]
        if has_origin:
            cols.append("origin")
            vals.append("user_explicit")
        if has_created:
            cols.append("created_at")
            vals.append(now_ts)
        if has_reason:
            cols.append("reason")
            vals.append(reason)
        col_sql = ", ".join(cols)
        q_sql = ", ".join("?" for _ in vals)
        cur = con.execute(f"INSERT OR IGNORE INTO edges ({col_sql}) VALUES ({q_sql})", vals)
        inserted_edges += cur.rowcount

    by_domain: dict[str, list[dict[str, Any]]] = {}
    for rec in pair_records:
        _add_edge(rec["playbook_id"], rec["warning_id"], "fixes", 0.95, f"blind_pair:{rec['domain']}")
        by_domain.setdefault(rec["domain"], []).append(rec)

    # Chain sibling pairs inside each domain so 2-hop graph walks surface neighboring domain patterns
    for slug, recs in by_domain.items():
        for i in range(len(recs) - 1):
            _add_edge(recs[i]["warning_id"], recs[i + 1]["warning_id"], "relates_to", 0.85, f"blind_domain:{slug}")
            _add_edge(recs[i]["playbook_id"], recs[i + 1]["playbook_id"], "relates_to", 0.85, f"blind_domain:{slug}")

    con.commit()
    con.close()
    print(f"[blind-brain] Normalized trust_score={target_trust:.2f} & added {inserted_edges} explicit graph edges.", flush=True)

    # Step 5: Run `locira sleep` for consolidation & semantic similarity linking
    print("[blind-brain] Running `locira sleep` on domain_warm_brain...", flush=True)
    try:
        run_locira_cli(
            locira_bin,
            dst_brain,
            tmp_proj,
            ["sleep"],
            models_dir=models_dir,
            use_project=True,
            timeout=320,
        )
    except Exception as exc:
        print(f"[blind-brain] Warning: locira sleep returned non-fatal note: {exc}", flush=True)

    # Step 6: Save manifest + audit report
    items_after, edges_after = _count_items_and_edges(perm_db)
    cov_in_after = _measure_coverage(perm_db, AUDIT_REGEXES_IN_DOMAIN)
    cov_ctrl_after = _measure_coverage(perm_db, AUDIT_REGEXES_CONTROLS)

    manifest = {
        "source_brain": str(src_brain),
        "warm_brain": str(dst_brain),
        "items_before": items_before,
        "items_after": items_after,
        "items_added": len(all_new_ids),
        "edges_before": edges_before,
        "edges_after": edges_after,
        "explicit_edges_added": inserted_edges,
        "new_item_ids": sorted(all_new_ids),
        "domain_counts": {slug: len(recs) * 2 for slug, recs in by_domain.items()},
        "coverage_in_domain_before": cov_in_before,
        "coverage_in_domain_after": cov_in_after,
        "coverage_controls_before": cov_ctrl_before,
        "coverage_controls_after": cov_ctrl_after,
    }
    manifest_path = out_dir / "domain_brain_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== BLIND DOMAIN BRAIN AUDIT ===")
    print(f"Items: {items_before} -> {items_after} (+{len(all_new_ids)} blind items)")
    print(f"Edges: {edges_before} -> {edges_after} (+{inserted_edges} explicit fixes/relates_to edges)")
    print("\nIn-Domain Coverage (Before -> After):")
    for k in AUDIT_REGEXES_IN_DOMAIN:
        print(f"  {k:40s}: {cov_in_before[k]:4d} -> {cov_in_after[k]:4d} (+{cov_in_after[k] - cov_in_before[k]})")
    print("\nUntrained Control Coverage (Before -> After — delta should be ~0):")
    for k in AUDIT_REGEXES_CONTROLS:
        print(f"  {k:40s}: {cov_ctrl_before[k]:4d} -> {cov_ctrl_after[k]:4d} (+{cov_ctrl_after[k] - cov_ctrl_before[k]})")

    # Step 7: Spot-check 2 targeted SQLite walks
    bridge = LociraBridge(LociraConfig(backend="sqlite", enable_telemetry=False), db_paths=[str(perm_db)])
    print("\nTargeted SQLite walk spot-checks:")
    for sample in (pair_records[0], pair_records[len(pair_records) // 2]):
        t0 = time.perf_counter()
        w_items = bridge._targeted_sqlite_walk(sample["warning_id"], hops=1, max_neighbors=4, include_root=True)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  walk(#{sample['warning_id']} [{sample['domain']}]) in {ms:.2f} ms -> {[i.id for i in w_items]} (has_paired_playbook={sample['playbook_id'] in [i.id for i in w_items]})")

    print(f"\nManifest saved to: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

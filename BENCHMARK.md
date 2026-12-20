# Callosa Benchmark Guide & Empirical Results

This document describes how we benchmark **Callosa** + **Locira** + **Hermes** end-to-end on public coding and systems benchmarks, reports all verified results to date (including failures and limitations), and provides copy-paste instructions to reproduce the **20-task Terminal-Bench 2.0 study** with your own model using the bundled lightweight sample brain (`bench/presets/tb2-domain-sample-312.ctxpack`).

---

## 1. Experimental Methodology

### 1.1 Paired 3-Arm Design (`callosa hermes-bench`)
Every benchmark runs three isolated arms against the exact same frozen LLM, Docker task images, turn limits, token caps, and wall-clock budgets — without modifying `~/.hermes`, `~/.locira`, or any user brain:

| Arm | Name | Memory State | Runtime |
| :--- | :--- | :--- | :--- |
| **Run 1** | Stock Hermes + Cold Locira | Starts empty (`0` memories; same as passthrough) | Direct to model via metering proxy |
| **Run 2** | Stock Hermes + Warm Locira | Warm brain snapshot (merged with Run 1 passing lessons + `locira sleep`) | Direct to model via metering proxy (Turn-0 prefetch + `memory_*` tools) |
| **Run 3** | Hermes + Callosa (`Arm 3`) + Warm Locira | **Exact same** warm brain snapshot as Run 2 | Callosa cognitive proxy (mid-thought first-person inner voice + `[walk #id]` / `[recall "..."]`) |

- **`Run 2 vs Run 1`** isolates the effect of **Locira memory** alone.
- **`Run 3 vs Run 2`** isolates the effect of **Callosa's mid-thought subconscious stream and inline graph walks** against the exact same memory store.

### 1.2 Metering & Fairness Controls
- **Exact Server-Reported Tokens & KV Cache:** `MeteringProxyServer` (`bench/hermes_bench/metering_proxy.py`) captures OpenAI `usage` and `prompt_tokens_details.cached_tokens` (or Radiance/llama.cpp `timings.cache_n`) directly from the upstream stream. All local Radiance configs run with prefix checkpointing enabled (`checkpoint-slots: 32`, `checkpoint-dtype: bf16`), yielding `~80–91%` live KV cache hit rates.
- **Cross-Task Isolation:** `task_id` is captured at `do_POST` entry (preventing misattribution), SSE disconnects cancel upstream futures immediately, `hermes chat` runs in its own process group (`start_new_session=True`), isolated task `hermes gateway` daemons are stopped before/after every task, and Docker containers are cleaned by unique `callosa-bench-session` labels (`0` leaked containers).
- **Identical Caps:** All 3 arms share the same `reasoning=medium`, `max_turns=35`, `run_budget=300s`, and `max_completion_tokens=24576`.
- **Zero Synthetic Failure Notes:** `record_leakage_safe_episode_memory()` only saves workflow lessons from passing Run 1 tasks (never reads `tests/` or `solution/`, and never records synthetic `"unsolved"` warnings).
- **Inner-Voice Mode (`v0.5+` default):** Callosa injects natural first-person recollections (`"Wait — I remember a warning here (#8270): ..."`) and plain-text inline verbs (`[walk #id]`, `[recall "topic"]`, `[lineage #id]`), avoiding XML `<intuition>`/`<mem>` cloning loops and stripping unclosed mid-stream hints (`_INLINE_MEMORY_HINTS_RE`) so echoed text cannot self-trigger lookups.
- **Sub-Millisecond Graph Walk & Curiosity Filtering:** `_targeted_sqlite_walk(..., include_root=True)` traverses Locira's indexed `edges(src_id, rel)` / `edges(dst_id, rel)` schema in `<1.2 ms` (even on `13k+` items / `307k+` edges), returning the full untruncated root memory plus weight-sorted neighbors. `_is_interrogative_meta_item()` filters curiosity meta-questions (`Why ...?`, `Does ...?`, `Can a ...?`) out of `amygdala` interrupts.

### 1.3 Zero-Peeking Blind Domain Training Protocol
Initial Terminal-Bench 2.0 testing against `coding-core-v1` (`12,861` Python/coding memories) revealed that **8 of 10 TB2 domains had literally zero matching items** — testing distractor resilience rather than domain-memory utility.

To run an honest domain-utility test without teaching to the test, [`bench/build_blind_domain_brain.py`](./bench/build_blind_domain_brain.py):
1. Generates **156 paired engineering memories** (`312` items: `156` `amygdala` warnings + `156` `neocortex` playbooks, all `trust_score=1.0`) purely from **6 broad practitioner curricula** — with **zero access** to `.bench_cache/terminal-bench-2/`, task prompts, Dockerfiles, tests, or solutions.
2. Embeds them inside the full `12,861`-item `coding-core-v1` clone (a realistic haystack, not a tiny toy store), inserts `456` explicit `fixes` / `relates_to` edges, and runs `locira sleep` (`253,951 → 307,171` edges).
3. Deliberately leaves **6 TB2 domains completely untrained** as built-in out-of-domain negative controls (`log-summary-date-ranges`, `chess-best-move`, `portfolio-optimization`, `constraints-scheduling`, `dna-assembly`, `protein-assembly`).

### 1.4 Test Conditions & Timeout Disclosure
All reported runs share the following exact environment and configuration:

- **Model & Inference Server:** `Qwen4-35B-A3B-Unbound` served locally via Switchgear → Radiance 2.7.0 (`http://127.0.0.1:8000/v1`, `checkpoint-slots: 32`, `checkpoint-dtype: bf16`).
- **Agent & Sandbox:** Stock Hermes (`hermes chat -Q --oneshot --yolo`), isolated per-task `HERMES_HOME` + `LOCIRA_HOME`, Docker container per task (`4` CPU, `6144 MB` RAM, `20480 MB` disk, `docker_network: true`, `container_persistent: true`, minimal CLI toolsets `["file", "terminal", "todo", "memory"]`, `plugins.enabled: ["locira"]`, `locira_sync_turns: false`).
- **Uniform Task Limits (Identical Across Runs 1–3):**
  - *Original `300s` study (Sections 2.1–2.4):* `reasoning=medium`, `max_turns=35`, `run_budget=300s` (`360s` hard process-group timeout), `max_completion_tokens=24576`.
  - *Official-timeout TB2 study (Section 2.5):* `reasoning=medium`, `max_turns=80`, `--run-budget 0` (unclamped official per-task `task.toml` budgets: `900s–3600s`; `terminal.timeout` scaled to `min(600, max(180, budget // 3))`), `max_completion_tokens=24576`.
- **Callosa Arm 3 Runtime Settings (Current Promoted Defaults in `configs/default.toml`):** `injection_style="inner_voice"`, `inner_voice_prompt_mode="standard"`, `echo_inner_voice_downstream=false`, `min_clause_tokens=24`, `max_window_tokens=40`, `cooldown_tokens=150`, `max_subconscious_interrupts=6`, `max_session_interrupts=0`, `max_conscious_calls=4`, `whisper_max_tokens=320`, `mem_max_tokens=1200`, `tau_amyg=0.80`, `tau_neocortex=0.54`, async background scans, `CodeContextTracker.feed_prose()` mid-code guard + prose-boundary deferred injection, no `tool_calls`/`length` interception, compaction-safe & content-similarity dedup, aborted-stream metrics flush, indexed SQLite `_targeted_sqlite_walk(..., include_root=True)` + `has_neighbors()`, and `_is_interrogative_meta_item()` curiosity filter. *(Section 2.4 used the earlier blocking-scan `v1` config with `whisper_max_tokens=150`, `tau_amyg=1.00`, `echo_inner_voice_downstream=true`.)*

> **Terminal-Bench 2.0 Timeout Disclosure:** Our uniform `--run-budget 300` (`360s` hard cutoff) is significantly tighter than Terminal-Bench 2.0's official per-task `task.toml` `agent.timeout_sec` values across the 20 preset tasks:
> - **`900s` (15 min) — 8 tasks:** `sparql-university`, `fix-code-vulnerability`, `cancel-async-tasks`, `configure-git-webserver`, `log-summary-date-ranges`, `build-cython-ext`, `chess-best-move`, `model-extraction-relu-logits`
> - **`1200s` (20 min) — 1 task:** `constraints-scheduling`
> - **`1800s` (30 min) — 7 tasks:** `mcmc-sampling-stan`, `extract-moves-from-video`, `llm-inference-batching-scheduler`, `feal-differential-cryptanalysis`, `feal-linear-cryptanalysis`, `dna-assembly`, `protein-assembly`
> - **`3600s` (60 min) — 4 tasks:** `train-fasttext`, `bn-fit-modify`, `video-processing`, `portfolio-optimization`
>
> All 3 arms share the exact same `300s` cap for an apples-to-apples paired comparison (~3.5 hours total for 60 task-runs). Because of this tighter budget, these results should **not** be compared directly to official full-timeout TB2 leaderboard scores. Users wanting longer per-task runs can pass `--run-budget 900` (or higher).

---

## 2. Verified Benchmark Results

All runs below were executed locally on **`Qwen4-35B-A3B-Unbound`** (Switchgear → Radiance 2.7.0, `checkpoint-slots: 32`, `bf16`).

### 2.1 SWE-bench Verified Mini (10 Tasks, `coding-core-v1`, XML Mid-Sentence `v3`)
Stratified Django/Sphinx tasks, `max_turns=35`, `run_budget=300s`, `tau_amyg=1.06`:

| Run | Score | Total Tokens | Cache Rate | Total Time | Rep Aborts | Callosa Int. / Verbs | XML Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1: Cold Locira | **9/10 (90.0%)** | `13,466,461` | `91.0%` | `2209.3s` | `0/10` | - | - |
| Run 2: Warm `coding-core-v1` | **10/10 (100.0%)** | `11,616,350` (-13.7% vs R1) | `89.9%` | `1926.2s` (-12.8% vs R1) | `0/10` | - | - |
| Run 3: Callosa Arm 3 + Warm | **9/10 (90.0%)** | **`10,749,167`** (-20.2% vs R1, -7.5% vs R2) | **`90.2%`** | **`1693.5s`** (-23.3% vs R1, -12.1% vs R2) | **`0/10`** | `8` / `0` | **`0`** |

*Takeaway:* Hit a `90–100%` ceiling on score, motivating the move to harder Terminal-Bench 2.0 tasks. Callosa cut total runtime by **23.3% vs R1** and **12.1% vs R2** and total tokens by **20.2% vs R1** / **7.5% vs R2** with zero repetition aborts and zero XML leaks.

### 2.2 Terminal-Bench 2.0 Hard Baseline (10 Tasks, `coding-core-v1`, Pre-Domain-Training)
`max_turns=35`, `run_budget=300s`, `tau_amyg=0.98`, `tau_neocortex=0.70` (XML mode, prior to inner-voice upgrade):

| Run | Score | Total Tokens (Completion) | Cache Rate | Total Time | Rep Aborts | Callosa Int. / Verbs | XML Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1: Cold Locira | **5/10 (50.0%)** | `3,981,747` (`295,052`) | `80.7%` | `2399.3s` | `0/10` | - | - |
| Run 2: Warm `coding-core-v1` | **5/10 (50.0%)** | `6,199,728` (`341,577`) | `85.7%` | `2535.8s` | `0/10` | - | - |
| Run 3: Callosa Arm 3 + Warm | **5/10 (50.0%)** | `5,333,157` (**-14.0% vs R2**; comp `-40.9%` vs R2) | `84.9%` | **`1914.6s`** (**-20.2% vs R1, -24.5% vs R2**) | **`0/10`** | `14` / `0` | `1` (non-fatal) |

*Standout wins:* `feal-differential-cryptanalysis` (`PASS 117.1s / 297k` vs R2 `360.1s / 992k`, **3.1× faster / -70% tokens**), `sparql-university` (`PASS 108.2s / 409k` vs R2 `207.8s / 1.09M`, **1.9× faster / -62.5% tokens**), `llm-inference-batching-scheduler` (`PASS 275.7s` vs R2 `360.1s`).

*Honest findings that drove the next revision:*
1. `8/10` TB2 domains had **0** items in `coding-core-v1` (only `security`: 39, `asyncio`: 66).
2. `0` voluntary `<brain/>` XML verbs occurred across both SWE-bench `v3` and TB2.
3. `1` curiosity meta-question (`#3470`: *"Why do inverted-condition bugs..."*) fired from `amygdala`, and `1` non-fatal fabricated `<intuition id="4522">` echo occurred in `fix-code-vulnerability`.

### 2.3 First-Person Inner-Voice & `[walk #id]` Verification
- **Live Radiance proxy check (`coding-core-v1`, AES-256 R6 prompt):** Callosa fired `#8270` (`amygdala`, `ratio=1.211`) in natural first-person inner voice with **0 XML leaks**; Qwen4 **voluntarily emitted `[walk #8270]`** on its first continuation; Callosa returned full `#8270` + 5 linked neighbors (`#8271`, `#10043`, `#8194`, `#10250`, `#8345`) via targeted SQLite walk (`0.63 ms`) and resumed cleanly (`4.37s` total, `prefix_resumes=2`, `bounded_fallbacks=0`).
- **3-task TB2 inner-voice trial (`tb2_inner_voice_trial`):**
  - `cancel-async-tasks`: **PASS** `38.4s / 87k` (flipped from FAIL in prior R2 `101.7s / 343k` & R3 `66.0s / 187k`).
  - `configure-git-webserver`: **PASS** `66.5s / 159k` (flipped from FAIL in prior R2 `144.3s / 947k` & R3 `153.7s / 1,038k`).
  - `feal-differential-cryptanalysis`: FAIL `91.2s / 10k` (`callosa(S/I/V)=0/0/0`, raw turn-0 Qwen4 repetition abort before Callosa scanned).
  - **0 leaked Docker containers**, **0 XML leaks**, **0 curiosity questions**.
  - Forensic audit caught two subtle quirks (unclosed mid-stream hint matching `[walk #6339]` before `)`, and trailing-comma numeric completion artifacts) — both fixed in `callosa/proxy.py` and `callosa/verbs.py` prior to the 20-task study.

### 2.4 20-Task Blind-Domain Study (`tb2-20-domain-study`)
**Status:** **Complete** (`60/60` task-runs finished cleanly, `0` leaked Docker containers, `0` XML leaks across all 60 runs).
Artifacts: `bench_results/tb2_20_domain_study/{SUMMARY.md,results.json,report.html,domain_brain_manifest.json,blind_domain_corpus.json}`.

**Verified Blind Domain Brain Coverage (`12,861 → 13,177` items | `253,951 → 307,171` edges):**

| Domain / Control Group | Before → After |
| :--- | :---: |
| `sparql / rdf / turtle` | `0 → 36` |
| `stan / mcmc / cmdstan` | `0 → 30` |
| `video / ffmpeg / opencv` | `0 → 50` |
| `llm batching / kv cache` | `0 → 11` |
| `feistel / cryptanalysis` | `0 → 44` |
| `fasttext / word2vec` | `0 → 21` |
| `bayesian network / bnlearn` | `0 → 14` |
| `cython / c-ext` | `10 → 27` |
| `git http / nginx / fcgiwrap` | `0 → 47` |
| `security / crlf / injection` (existing) | `39 → 40` |
| `asyncio / cancel / semaphore` (existing) | `66 → 66` |
| **All 6 untrained controls** (`log-summary`, `chess`, `portfolio`, `constraints`, `dna-assembly`, `protein-assembly`) | **`0 → 0` each** |

**Final Scorecard (`bench_results/tb2_20_domain_study`):**

| Run | Overall (20) | In-Domain (14) | Controls (6) | Total Tokens | Comp. Tokens | Cache Rate | Total Time | Rep Aborts | Callosa I / V |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1: Cold Locira | **10/20 (50.0%)** | `7/14 (50.0%)` | `3/6 (50.0%)` | `11,438,037` | `789,923` | `83.7%` | `4698.5s` | `1/20` | - |
| Run 2: Warm `domain_warm_brain` | **9/20 (45.0%)** | `6/14 (42.9%)` | `3/6 (50.0%)` | `13,464,712` | `817,624` | `86.1%` | `5464.6s` | `0/20` | - |
| Run 3: Callosa Arm 3 + Warm | **8/20 (40.0%)** | `6/14 (42.9%)` | `2/6 (33.3%)` | `14,190,736` | `827,303` | **`86.9%`** (`88.7%` in-dom) | `5580.6s` | `1/20` | **`30` / `12`** |

*Statistical significance (exact paired McNemar):*
- In-Domain (`14`): R3 vs R2: `R3_only=2` (`configure-git-webserver`, `bn-fit-modify`), `R2_only=2` (`cancel-async-tasks`, `model-extraction-relu-logits`), `p=1.0000`.
- Controls (`6`): R3 vs R2: `R3_only=0`, `R2_only=1` (`constraints-scheduling`, `0` Callosa fires), `p=1.0000`.
- Overall (`20`): R2 vs R1 `-5.0 pp` (`p=1.0`), R3 vs R1 `-10.0 pp` (`p=0.625`), R3 vs R2 `-5.0 pp` (`p=1.0`). Under the tight `300s` budget, **no arm achieved a statistically significant score gain over Cold**.

**What Worked (Major Qualitative Wins):**
1. **Blind-domain retrieval + 100% Mid-Thought Delta Recall:** Across `8,638` scans, **`32` intuitions fired** (`30` recorded in task metrics; `2` during aborted/retried streams) — **`15/32 (46.9%)` were newly blind-trained domain items** (literally absent from `coding-core-v1`), and **`32/32 (100%)` were NOT in Run 2's Turn-0 prefetch**. Notable hits: `#13152`/`#13132`/`#13122` (git post-receive ownership, `denyCurrentBranch`, `GIT_WORK_TREE` — flipped `configure-git-webserver` from FAIL in both R1 & R2 → **PASS**), `#13260` (LLM static batching stall), `#13294`/`#13296`/`#13304` (Cython/NumPy builds), `#13342`/`#13360`/`#13361`/`#13362` (FEAL key recovery), `#13278`/`#13288` (FastText `-bucket`/UTF-8), `#13174` (CmdStan compile), `#13308` (ReLU kink points).
2. **Real voluntary `[walk #id]` calls inside Hermes (`12` total, `9` unique — vs `0` in XML mode):** Qwen4 voluntarily emitted `[walk #13132]`, `[walk #13152]`, `[walk #13260]`, `[walk #13308]`, `[walk #6060]`, `[walk #1361]`, `[walk #7742]`, and `[walk #11504]` mid-thought; `3` repeat calls were cleanly caught by dedup.
3. **Zero XML leaks, zero curiosity meta-questions, zero leaked Docker containers** across all 60 runs.

**Honest Bottlenecks Found (Next Iteration Targets):**
1. **Scan latency overhead (`1,490.8s` total across `8,638` scans, `p50=172.6ms`, `p95=210.6ms`):** Calling Locira HTTP `/v1/recall` inline on every clause consumed substantial wall-clock time on the tight `300s` budget (e.g., `model-extraction-relu-logits` ran `1,216` scans ≈ `210s`, and timed out in its `630s` verifier). Moving subconscious scanning to local SQLite/FTS+vector or running scans asynchronously off the stream critical path will reclaim most of this latency.
2. **Meta-chatter & over-interrupting under `300s`:** On `cancel-async-tasks`, `4` interrupts + `5` walks (`#6060`, `#1361`, `#7742` + 2 dedups) spent turns reasoning about the walk syntax itself (`281.2s` FAIL vs R2 `87.8s` PASS). Tightening `max_session_interrupts` / `tau_amyg` and stripping meta-instructions from the inner-voice prompt should reduce token overhead.
3. **Official TB2 timeout gap:** Under `300s`/`360s`, 30–60 min tasks (`extract-moves-from-video`, `train-fasttext`, `video-processing`, `dna-assembly`, `protein-assembly`) heavily timed out across all 3 arms; `feal-differential-cryptanalysis` (R2) and `model-extraction-relu-logits` (R3) also hit `630s` verifier timeouts.

### 2.5 Official Per-Task Timeouts (`tb2_20_official_timeouts`, `--run-budget 0`, `max_turns=80`) & Runtime Hardening
Re-running the 20-task blind-domain study with **true unclamped Terminal-Bench 2.0 per-task timeouts (`900s–3600s`)**, `max_turns=80`, and async background clause scanning (`domain_warm_brain` `13,177` + Run 1 passing lessons = `13,189` items) exposed and resolved every remaining Callosa-specific failure mode.

**Untouched 3-Arm Baseline (`tb2_20_official_timeouts`, Run 3 used `A5` with `echo_inner_voice_downstream=true`):**

| Run | Overall (20) | In-Domain (14) | Controls (6) | Total Tokens | Tok / Solved | Cache Rate | Total Time | Rep Aborts | Callosa I / V |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1: Cold Locira** | **11/20 (55.0%)** | `8/14 (57.1%)` | `3/6 (50.0%)` | `22.83M` | `2.08M` | **`87.6%`** | `9,821s` | `4/20` | - |
| **Run 2: Warm Locira** | **14/20 (70.0%)** | **`9/14 (64.3%)`** | **`5/6 (83.3%)`** | `23.28M` | **`1.66M`** | `86.1%` | `10,053s` | **`1/20`** | - |
| **Run 3: Callosa `A5`** (`echo=true`) | **10/20 (50.0%)** | `6/14 (42.9%)` | `4/6 (66.7%)` | `23.34M` | `2.33M` | `87.1%` | **`9,649s`** | `6/20` | `156` / `0` |

**Targeted Root-Cause Fixes Verified (`69/69` `pytest -v`, promoted into `configs/default.toml`):**
1. **`echo_inner_voice_downstream = false` (Stage E):** Eliminated Hermes `RunawayStreamWatch` cuts caused by streaming `TRIGGER:/FAILURE:/FIX:/VERIFY:` blocks downstream (`TRIGGER:` leaks `23 → 0`; `rep` aborts across the 6 failed tasks **`6/6 → 1/6`**; the sole remaining `rep` cut was a native Qwen4 `process_manage wait` hesitation loop ~203 clauses after the last injection).
2. **Mid-code / open-fence / heredoc scan guard + prose-boundary deferred injection (`callosa/monitor.py`, `callosa/proxy.py`):** Stopped Callosa from breaking unfinished Python/SQL drafts mid-line (`0` code-like fired clauses).
3. **Aborted-stream metrics flush (`callosa/proxy.py`, `bench/hermes_bench/metering_proxy.py`):** Flushes partial `proxy_request_complete` (`finish_reason="aborted"`, `aborted=True`) in `finally:` for exact trace parity.
4. **No dropping `tool_calls` or post-`length` resumes + compaction-safe & content-similarity dedup (`callosa/proxy.py`, `callosa/gate.py`):** Preserves tool calls when late scans finish, skips post-`length` resumes, carries session dedup across `[CONTEXT COMPACTION]` and immediate retries (skipping compaction summarizers), and suppresses near-duplicate warning floods via plural-normalized title overlap + content-token Jaccard similarity.

**Targeted Rerun Comparison (7 tasks rerun against the untouched `13,189`-item snapshot):**

| Task | `A5` (`echo=true`) | Fixed (`A6` / `v2` / `v3`) | Key Delta |
| :--- | :--- | :--- | :--- |
| `cancel-async-tasks` (`A6`) | FAIL `67.1s` · `0` tok · `rep=True` | **PASS `288.6s`** · `1.02M` · `91.9%` · `rep=False` | **FAIL → PASS**, rep gone |
| `llm-inference-batching-scheduler` (`A6 v2`) | FAIL `382.9s` · `435k` · `rep=True` | **PASS `490.6s`** · `1.08M` · `84.3%` · `rep=False` | **FAIL → PASS**, half of R2's `2.14M` tok |
| `feal-differential-cryptanalysis` (`A6 v3`) | FAIL `1,153s` · `1.76M` · `4` `length` | **PASS `550.6s`** · `1.22M` · `85.7%` · `15/19` blind | **FAIL → PASS**, `−52%` time, `−31%` tok, `0` dups |
| `mcmc-sampling-stan` (`A6`) | FAIL `580.3s` · `rep=True` · `7` leaks | FAIL `524.6s` · `2.86M` · `91.3%` · `rep=False` | RStan `/tmp` `.so` error in all 3 arms |
| `extract-moves-from-video` (`A6`) | FAIL `780.7s` · `rep=True` · `3` leaks | TIME `1,891.9s` · `1.79M` · `88.6%` · `rep=False` | rep & leaks gone |
| `video-processing` (`A6 v2`) | FAIL `1,205.6s` · `4.02M` · `rep=True` | FAIL `856.1s` · `2.68M` · `85.2%` · `rep=False` | rep & leaks gone, `−33%` tok |
| `feal-linear-cryptanalysis` (`A6 v2`) | FAIL `1,639.8s` · `rep=True` · `4` leaks | FAIL `1,048.6s` · `2.40M` · `86.7%` · `rep=True`* | leaks gone, native Qwen4 wait-loop |

> **Verification in progress:** Substituting those 7 targeted reruns into `tb2_20_official_timeouts` projects **`13/20 (65.0%)`** at **`9,491s`** (`24.91M` tok, `1.92M`/solved) — flipping **3/3** Callosa-caused regressions back to `PASS`. Because targeted swaps are *not* a substitute for a clean single-config run, a full clean 20-task Run 3 (`tb2_20_official_timeouts_a6_v3_run3`) and a full 3-arm Seed 2 run (`tb2_20_official_timeouts_seed2`) are currently running to deliver apples-to-apples and multi-seed avg/min/max results.

---

## 3. Try It Yourself (Passthrough vs Sample Brain)

The repository ships the exact pinned 20-task preset, auditable blind corpus, and standalone portable `.ctxpack` sample brain:
- Preset: [`bench/presets/tb2_20_domain_study.json`](./bench/presets/tb2_20_domain_study.json)
- Auditable JSON corpus: [`bench/presets/tb2_blind_domain_corpus.json`](./bench/presets/tb2_blind_domain_corpus.json) (`322 KB`, 156 paired warnings/playbooks)
- Standalone portable brain pack: [`bench/presets/tb2-domain-sample-312.ctxpack`](./bench/presets/tb2-domain-sample-312.ctxpack) (`146.3 KB`, `313` exported items, `format_version=2`, verified SHA-256 checksum & clean round-trip `locira pack import --trust-pack` into a fresh store)

> **Note on graph edges in `.ctxpack`:** Importing `tb2-domain-sample-312.ctxpack` restores and re-indexes all items for immediate recall; if you also want the full linked `fixes` / `relates_to` edges and semantic consolidation, run `locira sleep` after importing (or rebuild a full paired brain with `python bench/build_blind_domain_brain.py`).

### Step 1: Run Passthrough / Cold Baseline (Run 1)
```bash
# Official per-task TB2 timeouts (900-3600s, max_turns=80):
callosa hermes-bench \
  --preset tb2-20-domain-study \
  --runs 1 \
  --max-turns 80 \
  --run-budget 0 \
  --model <YOUR_MODEL> \
  --endpoint <YOUR_OPENAI_COMPAT_BASE_URL> \
  --output-dir bench_results/my_tb2_study
# (Pass --run-budget 300 --max-turns 35 for a faster ~3.5h capped comparison.)
```

### Step 2: Run Warm Locira (Run 2) & Callosa Arm 3 (Run 3) with the Sample Brain
```bash
callosa hermes-bench \
  --preset tb2-20-domain-study \
  --runs 2,3 \
  --max-turns 80 \
  --run-budget 0 \
  --warm-brain bench/presets/tb2-domain-sample-312.ctxpack \
  --model <YOUR_MODEL> \
  --endpoint <YOUR_OPENAI_COMPAT_BASE_URL> \
  --output-dir bench_results/my_tb2_study \
  --resume
```
*(Or run all 3 arms in a single command by omitting `--runs` and `--resume`.)*

### Step 3: Run the Stratified Forensic Audit
```bash
python bench/analyze_domain_study.py bench_results/my_tb2_study
```
This prints overall and stratified **In-Domain (14) vs Out-of-Domain Controls (6)** pass rates, exact paired McNemar $p$-values, token/cache/time deltas, **Mid-Thought Delta Recall** (how many Callosa intuitions were missed by Run 2's Turn-0 prefetch), conscious `[walk #id]` / `[recall "..."]` calls, XML leak checks, repetition aborts, and a Docker container leak check.

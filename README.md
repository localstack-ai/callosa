# Callosa (`v1.0`)

**Stream-Interleaved Subconscious Memory Control and Multi-Brain Reasoning for Any Frozen LLM.**

> **Companion Brain Engine:** [Locira](https://github.com/localstack-ai/locira) (`v1.1+`)

---

## Thesis

[Locira](https://github.com/localstack-ai/locira) keeps learned experience outside static weights inside a neuroanatomically organized, Mastery-Gated, bi-temporal memory engine (`1–11 ms` CPU recall). Yet today, most LLM integrations treat external memory like a passive filing cabinet: one upfront `recall()` call dumps a brief into the prompt, and the model reasons alone from there.

**Callosa** (named after the *corpus callosum*, the high-bandwidth tract uniting separate brain hemispheres) is a **model-agnostic Cognitive Runtime** that places Locira **inside the live thinking stream** of *any* frozen LLM — local or cloud. While the LLM thinks inside `<think>...</think>`, Callosa runs a dual-channel loop:

1. **Conscious Inline Memory Verbs (`[walk #id]`, `[recall "..."]`, `[lineage #id]`):** The model can pause mid-thought inside `<think>` to pull the full untruncated root memory and linked neighbors (`[walk #8270]`), query memory (`[recall "topic"]`), or trace belief evolution (`[lineage #415]`), backed by sub-millisecond indexed SQLite graph walks (`0.6–1.2 ms` on `13k+` items / `307k+` edges). Legacy XML verbs (`<brain op="..." />`) remain available via `proxy.injection_style = "xml"`.
2. **Subconscious Associative Monitor (First-Person Inner Voice):** Callosa listens asynchronously off the SSE critical path (1-slot coalesced) to completed *prose* thought clauses outside open code fences and shell heredocs, grounds pronouns using active `WorkingMemory.entity_anchors`, filters interrogative curiosity meta-questions, deduplicates concepts across compaction and retries, and runs a threshold-normalized **Metacognitive Interrupt Gate** ($\rho(m^\star) \ge 1.0$). Whenever reasoning drifts toward a known **Amygdala** hazard, matches a graduated **Basal Ganglia** (`3/3`) playbook, or collides with a superseded rule, Callosa defers to a clean prose sentence boundary and splices a varied, region-keyed first-person recollection mid-stream (without echoing injected text downstream to clients) — avoiding XML cloning loops and solving the *Metacognition Trap* where a model fails to query memory because it does not know what it forgot.

```mermaid
flowchart LR
    LLM["Frozen LLM (Any Local or Cloud Model)"] -->|"Live Thought Stream (&lt;think&gt; clauses)"| MON["Subconscious Monitor (Locira CPU Recall)"]
    LLM -->|"Inline Verbs: [walk #id] / [recall ...] / [lineage #id]"| VERB["Cognitive Verb Interpreter"]
    MON -->|"Candidate Hits + Curiosity Filter"| GATE["Metacognitive Interrupt Gate"]
    GATE -->|"First-Person Inner Voice (KV-Preserved)"| LLM
    VERB -->|"Full Root + Linked Neighbors (0.6-1.2 ms SQLite)"| LLM
    MON & VERB <-->|"Mounted Layers (X-Locira-Layers)"| LOCIRA["Locira Brains (Permanent + Project + .ctxpack Sub-Brains)"]
    LLM <-->|"Read / Compact"| WM["Structured Working Memory (PFC State)"]
    GATE & VERB -->|"Fire-and-Forget Telemetry"| VIZ["Locira 3D Living Brain Viewer"]
```

---

## Quick Start

```bash
git clone https://github.com/localstack-ai/callosa.git
cd callosa
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the unit + integration test suite and the deterministic 5-arm ablation benchmark:

```bash
pytest -v
callosa bench --transport mock --arms 0,1,2,3,4
```

*(If `locira` is installed on `PATH` or `~/.local/bin/locira`, `tests/test_locira_integration.py` automatically spins up an isolated ephemeral `locira ui` server against a temporary `LOCIRA_HOME` to test live HTTP recall, graph walks, telemetry, and MCP outcome reporting without touching your user brain stores.)*

---

## Connecting Locira & LLM Backends

### 1. Locira Memory Backend (`[locira]`)
Callosa supports `backend = "auto" | "http" | "sqlite"`:
- **Live HTTP/MCP + 3D Brain UI:** Run `locira ui` (default `http://127.0.0.1:8777`). Callosa auto-discovers `~/.locira/ui-runtime.json` (respecting `LOCIRA_HOME` and `CALLOSA_LOCIRA_URL`), sends `X-Locira-Layers`, and emits live `POST /v1/telemetry/event` pulses (`recall_start`, `convergence`, `spreading_edge`) plus two-level outcome attribution (`locira_report_outcome` via `/mcp`).
- **Direct Read-Only SQLite WAL:** Point `permanent_db_path` and `project_db_path` (or `CALLOSA_PERMANENT_DB` / `CALLOSA_PROJECT_DB`) at your SQLite WAL stores for sub-5 ms `?mode=ro` scans across both Locira's native schema and Callosa's benchmark schema.
- **Standalone Demo Brain:** Create a self-contained SQLite WAL demo store with:
  ```bash
  callosa init-demo-brain --db ./.locira/demo_memory.db
  ```

### 2. Mode A — Local KV-Preserved Streaming (`llama-server` / vLLM)
Expose `/v1/completions` with prompt/prefix caching enabled:

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 -c 8192

callosa run "Plan a zero-downtime migration to drop legacy_token from users" \
  --arm 3 \
  --transport local_kv \
  --endpoint http://127.0.0.1:8080/v1/completions \
  --model local \
  --db ./.locira/demo_memory.db
```

`LocalKVTransport` streams with `cache_prompt=True` and uses an **Append-Forward Policy** when an `<intuition>` or `<mem>` block is injected, preserving KV-cache prefix blocks across mid-thought interrupts.

### 3. Mode B — Universal Chat APIs (`b1` & `b2`)
Set your provider key (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `ANTHROPIC_API_KEY`):

```bash
# Mode B1 (visible CoT / reasoning_content stream)
callosa run "Audit our webhook retry worker before increasing concurrency" \
  --transport universal_api \
  --submode b1 \
  --endpoint https://openrouter.ai/api/v1/chat/completions \
  --model deepseek/deepseek-r1 \
  --db ./.locira/demo_memory.db

# Mode B2 (opaque or signed CoT via bounded continuation turns)
callosa run "Audit our webhook retry worker before increasing concurrency" \
  --transport universal_api \
  --submode b2 \
  --endpoint https://api.openai.com/v1/chat/completions \
  --model gpt-4.1 \
  --db ./.locira/demo_memory.db
```

---

## Configuration Profiles

- [`configs/default.toml`](./configs/default.toml) — Default tuned production profile (`echo_inner_voice_downstream = false`, `whisper_max_tokens = 320`, `cooldown_tokens = 150`, `max_subconscious_interrupts = 6`, `max_session_interrupts = 0`, `tau_amyg = 0.80`, `tau_neocortex = 0.54`, `max_conscious_calls = 4`, `mem_max_tokens = 1200`, `inner_voice_prompt_mode = "standard"`).
- [`configs/long_form.toml`](./configs/long_form.toml) — Tuned for long-form derivations & research synthesis (`cooldown_tokens = 180`, `whisper_max_tokens = 180`, `max_tokens = 16384`).

Pass any profile via `--config configs/long_form.toml` (or `--callosa-config <path>` on `callosa hermes-bench`).

---

## Hermes Agent Integration & Benchmark Notes

No upstream edits to Hermes (`~/.hermes/hermes-agent`) are required. All Hermes compatibility is implemented via isolated per-task `HERMES_HOME` config, Callosa's OpenAI-compatible proxy, and the `bench/hermes_bench/` runner.

### Fresh Hermes Install Setup (Live Interactive Use)

If Locira is already set up in Hermes and you point your model at the Callosa proxy, only these keys in `~/.hermes/config.yaml` are needed:

```yaml
model:
  default: Qwen4-35B-A3B-Unbound          # your reasoning model
  provider: callosa-proxy                 # or custom
  base_url: http://127.0.0.1:8790/v1      # Callosa proxy URL (must match custom_providers/providers if named)
  api_mode: chat_completions              # required so Callosa can intercept /v1/chat/completions reasoning streams

agent:
  reasoning_effort: medium                # required (any non-off level so reasoning_content streams to Callosa)
  max_turns: 60                           # recommended for multi-step coding tasks

memory:
  memory_enabled: true
  provider: locira
  locira_sync_turns: false                # recommended: prevents raw chat transcripts from flooding Callosa recall
  prefetch_spill_enabled: false           # recommended: keeps Turn-0 prompt compact and KV-cache-friendly
```

Recommended matching settings on the Callosa side (`configs/default.toml` or Callosa Studio):
- `proxy.enable_upfront_in_proxy = false` — avoids double-injecting Turn-0 memory alongside Hermes's Locira plugin.
- `proxy.echo_inner_voice_downstream = false` — keeps injected memories inside the model's `prefix: true` thinking without feeding them into Hermes's `RunawayStreamWatch` repetition detector.
- `proxy.cache_prompt = true` *(plus `checkpoint-slots: 32` / `checkpoint-dtype: bf16` on Radiance-class inference servers for high KV cache hit rates)*.

> **Tip:** Toggling routing in Callosa Studio (`callosa/hermes_bridge.py`) updates both `model.base_url` and any matching `providers`/`custom_providers` entry automatically while saving a one-time `config.yaml.callosa.bak` backup. The Docker, `--yolo`, toolset-restriction, and `HERMES_HOME` isolation notes below are **benchmark-only** and not required for normal interactive use.

### Running the 3-Arm Hermes Benchmark & Sample Brain

See [`BENCHMARK.md`](./BENCHMARK.md) for full methodology, all verified SWE-bench Verified Mini & Terminal-Bench 2.0 results, and the zero-peeking blind domain study (`14` in-domain + `6` untrained controls).

```bash
# Reproduce the pinned 20-task TB2 study with your own model + bundled 312-item sample brain (146 KB)
callosa hermes-bench \
  --preset tb2-20-domain-study \
  --warm-brain bench/presets/tb2-domain-sample-312.ctxpack \
  --model <YOUR_MODEL> \
  --endpoint <YOUR_OPENAI_COMPAT_BASE_URL> \
  --output-dir bench_results/my_tb2_study

# Or run passthrough (Run 1) first, then warm Locira + Callosa (Runs 2 & 3)
callosa hermes-bench --preset tb2-20-domain-study --runs 1 --model <YOUR_MODEL> --endpoint <YOUR_ENDPOINT> --output-dir bench_results/my_tb2_study
callosa hermes-bench --preset tb2-20-domain-study --runs 2,3 --warm-brain bench/presets/tb2-domain-sample-312.ctxpack --model <YOUR_MODEL> --endpoint <YOUR_ENDPOINT> --output-dir bench_results/my_tb2_study --resume

# Stratified forensic audit (In-Domain vs Out-of-Domain Controls + Mid-Thought Delta Recall)
python bench/analyze_domain_study.py bench_results/my_tb2_study

# SWE-bench Verified Mini (10 stratified django/sphinx tasks) with a warm Locira brain
callosa hermes-bench \
  --suite swebench-verified-mini \
  --limit 10 \
  --max-turns 35 \
  --run-budget 300 \
  --model Qwen4-35B-A3B-Unbound \
  --warm-brain coding-core-v1 \
  --output-dir bench_results/swebench_mini_10_coder
```

Outputs `SUMMARY.md`, `results.json`, `report.html`, `checkpoint.json`, and `proxy_metrics.jsonl` across Run 1 (Stock Hermes + Cold Locira), Run 2 (Stock Hermes + Warm Locira), and Run 3 (Hermes + Callosa `Arm 3` + Warm Locira).

### 1. Isolated Hermes `config.yaml` (`bench/hermes_bench/hermes_runner.py`)
- **Model routing:** `model.provider: custom`, `model.base_url` pointed at the local Callosa/metering proxy, `model.api_mode: chat_completions`.
- **Docker terminal backend:** `terminal.backend: docker`, `container_persistent: true`, `docker_mount_cwd_to_workspace: false`, and `docker_extra_args: ["--label", "callosa-bench-session=<token>"]` for deterministic per-task verification and cleanup.
- **Minimal toolsets & Locira isolation:** Restricts CLI toolsets to `["file", "terminal", "todo", "memory"]`, enables `plugins.enabled: ["locira"]`, sets `memory.provider: locira` with `locira_sync_turns: false`, and uses isolated per-task `HERMES_HOME` + `LOCIRA_HOME` with shared read-only `LOCIRA_MODELS_DIR` so `~/.hermes` and `~/.locira` are never modified.
- **No synthetic failure notes:** `record_leakage_safe_episode_memory` only records workflow lessons on passing Run 1 episodes; synthetic `"Run1 ... unsolved"` fallback notes were removed after they became top false-positive `amygdala` warnings on unrelated tasks.

### 2. Hermes Gateway Daemon Cleanup (`_stop_task_hermes_gateway`)
- `hermes chat -Q --oneshot` spawns a background `hermes gateway run --quiet --idle-exit` daemon keyed by `HERMES_HOME` path (`/run/user/<uid>/hermes-gw-<hash>/control.sock`).
- If a run is killed and the same `--output-dir` is reused, surviving daemons hold `control.sock` and an unlinked `state.db`, causing `StateDbReplacedError` and instant 0-token failures.
- `run_hermes_task` calls `_stop_task_hermes_gateway()` **before** invoking `hermes chat` and inside `finally:` afterwards (`hermes gateway stop` plus a `/proc/<pid>/environ` sweep matching only the exact isolated `task_hermes_home`, never `~/.hermes`).

### 3. Hermes Docker Sandbox Gotchas (`bench/hermes_bench/suites.py`)
- **`/tmp` `tmpfs` shadows `docker cp`:** Hermes launches containers with `--tmpfs /tmp:rw,nosuid,size=512m`, so `docker cp ... :/tmp/swebench_test.patch` lands on the underlying image layer invisible to the running container. The verifier pipes `test_patch` over `stdin` instead (`docker exec -i -w /testbed <cid> git apply -`) with an `--ignore-space-change --ignore-whitespace` fallback.
- **No `--allow-empty`:** Older `git` inside SWE-bench containers rejects `--allow-empty`; it was removed.
- **Empty new files in `test_patch`:** `_extract_patch_files()` parses `diff --git a/... b/...` headers in addition to `--- a/` / `+++ b/` so empty newly-created files (e.g., `tests/roots/test-toctree-index/conf.py` in `sphinx-doc__sphinx-10673`) are cleaned per-file via `git checkout --` with `rm -f` fallback before applying the gold test patch.
- **Django docstring test names:** `_django_test_modules()` derives clean `./tests/runtests.py` module names from `test_patch` instead of passing raw `PASS_TO_PASS` docstring strings (e.g., `'Ref #22047.'`).
- **Root-owned sandbox dirs on cleanup:** Docker writes root-owned files under `<hermes_home>/sandboxes/docker/default/home`. If deleting old result directories manually as a non-root user hits `Permission denied`, remove them with `docker run --rm -v <bench_results>:/cleanup <image> rm -rf /cleanup/<run_dir>`.

### 4. Hermes `RunawayStreamWatch`, XML Cloning & KV Cache Fixes
- **Mid-sentence continuation cues (`callosa/proxy.py`):** Ending an assistant `prefix: True` reasoning continuation on `</intuition>\n` causes hybrid models (`Qwen4-35B-A3B-Unbound`) to clone `<intuition>` blocks back-to-back and trip Hermes's 16k-char `RunawayStreamWatch` (`Stream cut: the reasoning turned into a runaway repetition loop`). Appending a mid-sentence cue with no trailing newline (`"Weighing memory #... above against the current task, "`, `"Using the memory lookup above, "`, `"Skipping that duplicate lookup and continuing my analysis: "`) eliminated XML cloning (`0` leaks across all 10 Run 3 `v3` tasks).
- **Removed XML templates & embedded verb triggers (`callosa/prompts.py`, `callosa/verbs.py`, `callosa/proxy.py`):** Removed the `<intuition id="412" ...>` few-shot XML example from `STREAM_CONDITIONING_HEADER`, removed literal `<brain op="walk" .../>` tags from `format_intuition_block()` truncation hints, added `_strip_xml_memory_blocks()` before `_BRAIN_TAG_COMPLETE_RE` matching, and added a single-dedup-per-turn guard (`deduped_verbs_this_turn`) so duplicate `<brain/>` tags cannot loop.
- **Hermes tool-name filtering (`callosa/working_memory.py`, `callosa/monitor.py`):** Filters Hermes tool names (`write_file`, `read_file`, `patch_file`, `search_files`, `list_files`, `terminal`, `execute_code`, `memory_recall`, `memory_remember`, `memory_lesson_add`, `memory_lesson_outcome`, `apply_patch`, `run_command`, `todo`) from entity anchors and grounded clause queries.
- **KV prefix stability & Radiance checkpointing (`callosa/proxy.py`):** `WorkingMemory` is anchored on the first user message so `messages[0]` remains byte-identical across turns (~90% KV cache hit rate with Radiance `checkpoint-slots: 32`, `checkpoint-dtype: bf16`).
- **Disconnect cancellation & token cap (`bench/hermes_bench/metering_proxy.py`, `bench/hermes_bench/runner.py`):** Captures `task_id` at `do_POST` entry (preventing cross-task misattribution), cancels in-flight upstream futures on SSE disconnect (`OSError`) and via `cancel_in_flight()` in `run_hermes_task`'s `finally:` block, and enforces `max_completion_tokens=24576` identically across Runs 1–3 so runaway turns cannot lock the GPU into the next task.
- **First-person inner-voice injection, varied leads & inline `[walk #id]` verbs (default):** `proxy.injection_style = "inner_voice"` with `echo_inner_voice_downstream = false` keeps injected memories inside the model's `prefix: true` thinking without feeding `TRIGGER:/FAILURE:/FIX:/VERIFY:` blocks into Hermes's `RunawayStreamWatch` repetition detector. Region-keyed first-person leads rotate deterministically by `item.id` with zero repeated trailing boilerplate cues (preventing induction-head copy-lock); `(related notes: [walk #ID]).` is appended only when `LociraBridge.has_neighbors()` finds active edges. Unclosed/complete hint strings and unclosed mid-stream code spans are stripped before verb matching (`_detect_newly_completed_verb()` strips the full segment rather than a 400-char window). Legacy XML mode remains available via `injection_style = "xml"`.
- **Non-blocking async scans, mid-code guard & deferred prose injection (`callosa/monitor.py`, `callosa/proxy.py`):** Background `asyncio.Task` scans run off the SSE stream (1-slot coalesced). `CodeContextTracker.feed_prose()` strips open Markdown code fences and shell heredocs line-by-line (even inside multi-line chunks), `is_code_line()` / `is_code_like_clause()` / `at_safe_injection_boundary()` prevent injecting prose mid-code or mid-word, and pending intuitions defer until a clean prose sentence boundary. Once `tool_calls` deltas appear or `finish_reason == "length"` is hit, Callosa never drops tool calls or triggers extra post-`length` resume passes.
- **Compaction-safe dedup, content similarity & aborted-stream metering (`callosa/gate.py`, `callosa/proxy.py`, `bench/hermes_bench/metering_proxy.py`):** `_stable_sys_key()` carries delivered IDs, titles, and content snippets across `[CONTEXT COMPACTION]` and immediate retries after `length`/`aborted`, while disabling subconscious/verb scans on internal compaction-summarizer helper requests. `MetacognitiveGate` adds light plural normalization, 3-token title overlap coefficient, and content-token Jaccard similarity (`>= 0.40` suppress, `>= 0.28` `0.55×` penalty) to block near-duplicate warning floods without suppressing distinct domain notes. Aborted SSE streams flush partial `proxy_request_complete` (`finish_reason="aborted"`, `aborted=True`) with exact trace parity.
- **Uncapped SQLite graph walk & official TB2 timeout support (`callosa/locira_bridge.py`, `callosa/verbs.py`, `bench/hermes_bench/`):** `_targeted_sqlite_walk(..., include_root=True)` uses indexed `edges(src_id, rel)` / `edges(dst_id, rel)` lookups (`0.6–1.2 ms` on `13k+` items / `307k+` edges) and `format_mem_inner_voice()` never truncates the walk root (`mem_max_tokens = 1200`). `callosa hermes-bench` accepts `--run-budget 0` (respecting official unclamped per-task TB2 `900s–3600s` timeouts and scaling `terminal.timeout`) and `--callosa-config <toml>` (preserving explicit overrides without auto-tuning).
- **Large-brain gating & curiosity filtering (`callosa/gate.py`, `callosa/config.py`, `configs/default.toml`):** Filters interrogative curiosity meta-questions (`Why ...?`, `Does ...?`, `Can a ...?`, while keeping concrete warnings like `"Do not ..."`) in `score_candidate()`. `gate.can_fire_now()` short-circuits `budget`, `cooldown`, and `session_budget` before issuing HTTP Locira recalls. Promoted `configs/default.toml` defaults: `min_clause_tokens=24`, `max_window_tokens=40`, `cooldown_tokens=150`, `max_subconscious_interrupts=6`, `max_session_interrupts=0`, `whisper_max_tokens=320`, `tau_amyg=0.80`, `tau_neocortex=0.54`, `max_conscious_calls=4`, `mem_max_tokens=1200`.
- **Hardened container & process-group teardown (`bench/hermes_bench/hermes_runner.py`):** Runs `hermes chat` in its own process group (`start_new_session=True`), stops the isolated task gateway before removing containers, retries `docker kill` + `docker rm -f -v` with timeout suppression and backoff, and sweeps any remaining session-prefix containers via `cleanup_containers_by_prefix()`.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `callosa init-demo-brain --db PATH` | Creates a Locira-compatible SQLite WAL database with sample multi-region memories and causal edges. |
| `callosa run PROMPT [OPTIONS]` | Executes a single task through the Callosa runtime (`--arm 0..4`, `--transport local_kv\|universal_api\|mock`, `--brains permanent,project`). |
| `callosa chat [OPTIONS]` | Interactive multi-turn REPL preserving `WorkingMemory` across turns. |
| `callosa bench [OPTIONS]` | Runs the 5-arm ablation benchmark across `Suites 1–4`, verifies non-telegraphing pre-checks, computes McNemar exact $p$-values & bootstrap 95% CIs (`H1`–`H5`), and writes `SCORECARD.md`. |
| `callosa hermes-bench [OPTIONS]` | Runs the 3-arm Hermes + Locira + Callosa benchmark on `terminal-bench-2` or `swebench-verified-mini`, supporting `--preset <name\|path>` and `.ctxpack` / directory / named `--warm-brain` inputs. |
| `callosa trace PATH` | Pretty-prints a recorded `traces/<run_id>.jsonl` file. |

---

## Repository Structure

```text
callosa/
├── BENCHMARK.md                   # Reproducible methodology, verified results & sample-brain guide
├── configs/
│   ├── default.toml               # Default runtime, inner-voice proxy, gate & transport settings
│   └── long_form.toml             # Long-form reasoning & derivation profile
├── callosa/
│   ├── attribution.py             # JSONL trace logger + two-level Mastery Gate feedback
│   ├── cli.py                     # CLI entrypoint (`callosa`)
│   ├── config.py                  # TOML + environment configuration models
│   ├── gate.py                    # Threshold-normalized MetacognitiveGate + curiosity/topic/session dedup
│   ├── hermes_bridge.py           # Surgical Hermes profile routing & restore helper
│   ├── locira_bridge.py           # Dual HTTP/MCP + sub-ms indexed SQLite walk bridge & 3D telemetry
│   ├── models.py                  # Core Pydantic data models
│   ├── monitor.py                 # Clause boundary buffer + entity-grounded scan query builder
│   ├── prompts.py                 # Inner-voice & legacy XML stream-conditioning headers
│   ├── proxy.py                   # OpenAI-compatible streaming proxy + prefix continuation & hint stripping
│   ├── runtime.py                 # Arm 0–4 orchestrator + Cognitive Council (Arm 4)
│   ├── verbs.py                   # Inline [walk #id] / [recall "..."] & legacy <brain .../> parser/formatters
│   ├── working_memory.py          # Bounded PFC state + entity_anchors extraction
│   └── transport/
│       ├── base.py                # Async TransportAdapter protocol
│       ├── local_kv.py            # Mode A KV-preserved completions adapter
│       ├── universal_api.py       # Mode B1 / B2 chat completions adapter
│       └── mock.py                # Deterministic streaming simulator for CI
├── bench/
│   ├── hermes_bench/              # 3-arm Hermes + Locira + Callosa public benchmark harness
│   ├── presets/                   # Pinned 20-task TB2 preset, blind corpus JSON & 312-item .ctxpack
│   ├── build_blind_domain_brain.py # Zero-peeking blind domain brain builder
│   ├── analyze_domain_study.py    # Stratified In-Domain vs Control + delta-recall analyzer
│   ├── runner.py                  # 5-arm benchmark runner + pre-check gates + H1-H5 scorecard
│   ├── stats.py                   # Exact paired McNemar test + bootstrap CI + percentiles
│   ├── flashy_brain_demo.py       # Executable Before/After domain-brain demo
│   ├── showcase_eval.py           # Executable trap & multi-hop showcase eval
│   └── suites/                    # Suites 1-4 (Traps, Multi-Hop, Cross-Brain, Distractors)
└── tests/
    ├── test_callosa.py            # Unit tests for gate, curiosity filter, inner voice & bracket verbs
    ├── test_hermes_bench.py       # Unit tests for SWE-bench/TB2 adapters, presets, metering & cleanup
    ├── test_locira_integration.py # Live ephemeral Locira HTTP/MCP/WAL & targeted SQLite walk tests
    └── test_proxy.py              # Unit tests for proxy routing, inner voice, dedup, cues & metering
```

---

## Key Verified Invariants

1. **No Cross-Region Threshold Masking (`gate.py`):** Evaluates $\rho(q_t, m) = S(q_t, m) / \tau_{r(m)}$ so low-priority `hippocampus` candidates never mask urgent `amygdala` warnings clearing $\tau_{\text{amyg}}$.
2. **Anaphora-Safe Clause Scanning (`monitor.py`):** Grounds every subconscious scan query with `[ctx: ...]` entity anchors from `WorkingMemory`.
3. **Mandatory Non-Telegraphing Pre-Checks (`bench/runner.py`):** Verifies upfront `Arm 1` recall on the raw prompt does not leak hidden `Suite 1` traps or `Suite 2` hop-2 nodes before scoring.
4. **Two-Level Mastery Gate Attribution (`attribution.py`):** Promotes via `locira_report_outcome` **only** when `local_adoption == "adopted"` and `episode_verdict == "pass"`, protecting valid warnings from unfair decay on unrelated downstream failures.

---

## License

> Required Notice: Copyright 2026 Kurt Laughton (https://github.com/localstack-ai/callosa)

Callosa is dual-licensed:

- **Noncommercial & Hobbyist Use (Free):** Licensed under the [**PolyForm Noncommercial License 1.0.0**](./LICENSE) (`PolyForm-Noncommercial-1.0.0`). Personal projects, hobbyist use, research, education, and noncommercial organizations may use, modify, and distribute Callosa free of charge under those terms (preserving the `Required Notice:` in [`NOTICE`](./NOTICE)).
- **Commercial Use:** Any commercial use requires a separate commercial license from **Kurt Laughton**. For commercial licensing inquiries, contact **kurt@apex-outpost.com**.

# Callosa (`v2.0.0`)

**Stream-Interleaved Subconscious Memory Control, CPU-Only Neural Thalamus, and Multi-Brain Reasoning for Any Frozen LLM.**

> **Companion Brain Engine:** [Locira](https://github.com/localstack-ai/locira) (`v2.0.0+`)

---

## Thesis: Thinking *With* Brains, Not Before Them

[Locira `v2.0.0`](https://github.com/localstack-ai/locira) decouples **fluid reasoning** ($G_f$) from **crystallized domain expertise** ($G_c$) at turn boundaries via portable, CPU-native external brains (`1.24–11.01 ms` recall across seven neuroanatomical regions, governed by a cross-session **Mastery Gate**, bi-temporal `belief_triples`, and collision audits).

Yet decoupling at *turn boundaries* leaves three gaps during multi-step reasoning:

- **Trajectory blindness:** Upfront recall executes before reasoning starts, missing pitfalls, version clashes, and limiting-case caveats that only surface mid-plan.
- **The Metacognition Trap:** Delegating retrieval to outer tool calls assumes a model *knows what it forgot*. Frozen models are most overconfident right before repeating a prior mistake.
- **The portability–coupling trade-off:** Weight-coupled retrieval ties learned expertise to a single model checkpoint.

**Callosa `v2.0.0`** brings memory control **inside the live `<think>` stream** of any frozen LLM with **zero GPU VRAM overhead**:

1. **Neural Thalamus Gate (`callosa/thalamus.py`, CPU-only, 0 VRAM):** A two-tier CPU cascade replaces brittle lexical thresholds:
   - **Tier 1 (`tier1_nano_int8.zip`, `~174 MB`):** INT8 ONNX dual-head cross-encoder (`~18 ms` p50 on Ryzen 9 9950X) catching homonym noise, compliant thought polarity, and hesitation loops.
   - **Tier 2 (`qwen3-0.6b-Q8_0.gguf`, `610 MB`):** Lossless-prefix CPU `llama-server` distiller emitting 1-token `SKIP` or a crisp first-person `INJECT:` / `WRAP_UP:` sentence, guarded by **critical-literal preservation** (`check_literal_preservation`) so exact flags, hex constants, ports, and `Header: value` pairs are never mangled.
2. **Subconscious Push (Downstream-Hidden Inner Voice):** Completed prose clauses are scanned asynchronously off the SSE stream outside code fences and heredocs, then injected inside the model's first-person inner voice via KV-cache-preserving prefix continuation without echoing injected text downstream.
3. **Conscious Pull (Inline Graph Traversal):** With the **`W4` `universal_gated`** prompt, surfaced memories expose optional titled links (`(optional linked note: "<title>" — emit [walk #ID] only if relevant).`) so models pull full root memories and causal neighbors (`[walk #ID]`, `[recall "..."]`, `[lineage #ID]`) in `0.6–1.2 ms` over indexed SQLite without spending an outer tool turn.

```mermaid
flowchart LR
    LLM["Frozen LLM Policy (Local or Cloud)"] -->|"Live Prose Clauses (&lt;think&gt;)"| MON["Off-Path CPU Monitor"]
    LLM -->|"Inline Pull: [walk #id] / [recall] / [lineage #id]"| VERB["Indexed Graph Walker (0.6-1.2 ms)"]
    MON -->|"Candidates"| T1["Tier 1 INT8 ONNX\n(~18 ms CPU, 0 VRAM)"]
    T1 -->|"INJECT_NOW or loop_streak >= 2\n(clause >= 5)"| T2["Tier 2 Qwen3-0.6B Q8_0\n(CPU llama-server + literal guard)"]
    T1 & T2 -->|"First-Person Inner Voice\n(KV-Preserved, Downstream-Hidden)"| LLM
    VERB -->|"Full Root + Linked Neighbors"| LLM
    MON & VERB <-->|"Active Layers (X-Locira-Layers)"| LOCIRA["Locira v2.0.0"]
    LLM <-->|"Read / Compact"| WM["Working Memory (Entity Anchors)"]
```

---

## Empirical Results (`Callosa v2.0.0` — Neural Thalamus)

Earlier end-to-end Docker/Terminal-Bench 2.0 scorecards were retired from the README due to high container/timeout variance (`N=2` seeds) and a `98.7%`-untyped haystack brain. Below are the clean, leakage-free **OOD gate evaluations** and **live 3-model controlled ablations** (full tables and reproduction commands in [`BENCHMARK.md`](./BENCHMARK.md)).

### 1. Offline Held-Out OOD Gate (`Ryzen 9 9950X CPU`, 0 GPU VRAM)

| Gate Model | Size | CPU `p50` | `ood_test` Macro F1 | `coding-core-v1` F1 | `domain_warm_brain` F1 | Inkling OOD (`n=86`) F1 | Homonym FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Heuristic `MetacognitiveGate` | — | — | — | `0.211` | `0.226` | `0.383` | — |
| `tier1_nano_int8` (`tau=0.35`) | `174 MB` zip | **`18.0 ms`** | **`0.8068`** (`n=4,956`) | `0.633` (`3.0×`) | `0.615` (`2.7×`) | `0.684` (`1.8×`) | **`0.0%`** |
| `qwen3-0.6b-Q4_K_M` | `379 MB` | `152.5 ms` | `0.6874` (`n=300`) | `0.542` | `0.348` | `0.561` | `0.0%` |
| **`qwen3-0.6b-Q8_0` (`tau=0.15`)** | **`610 MB`** | **`294.6 ms` SKIP / `932.0 ms` FIRE** | **`0.7805`** (`n=300`) | **`0.701` (`3.3×`)** | **`0.684` (`3.0×`)** | **`0.780` (`2.0×`)** | **`0.0%`** |
| `qwen3-1.7b-Q4_K_M` | `1.06 GB` | `371.4 ms` | `0.6141` (`n=300`) | `0.056` | `0.054` | `0.000` | `0.0%` |
| `qwen3-1.7b-Q8_0` (`tau=0.35`) | `1.75 GB` | `800.5 ms` | `0.7705` (`n=300`) | `0.595` | `0.667` | `0.716` | `0.0%` |

*`Q4_K_M` collapsed recall on small gate models (dropping `1.7B` greedy Inkling OOD to `0.000` F1); switching to **`Q8_0` + first-token `n_probs` calibration (`SKIP`/`IN`/`WR`)** made `qwen3-0.6b-Q8_0` both faster and more accurate than `1.7B`.*

### 2. Live 3-Model Controlled Evaluation (`Round 1 → Round 2/3`)

Executed sequentially across three distinct model families using `configs/neural_thalamus.toml` (`T1=0.45`, `T2=0.35`, `loop_min_clause=5`, `tier2_literal_fallback=true`, `W4` `universal_gated`, `max_tokens=3500`):

| Metric | `Qwen4-35B-A3B-Unbound` | `Inkling-2-Mini-IQ4R` | `Mistral-5-Nano-Uncensored` |
| :--- | :---: | :---: | :---: |
| **S1 Causal: Bare Control** | `1/8` → `1/8` | `0/8` → `1/8` | `0/8` → `1/8` |
| **S1 Causal: `2_conv_iv`** | `4/8` → **`6/8`** | `5/8` → **`6/8`** | `8/8` → `5/8` |
| **S1 Causal: `4_hybrid_universal`** | — → **`6/8`** (`8/8` inj) | — → `1/8` (`3/8` inj) | — → **`5/8`** (R2) / `4/8` (R3) |
| **S2 `W4_universal_gated` Walk** | `4/4 w, 4/4 s, 2/2 FP` | `4/4 w, 2/4 s, 2/2 FP` | **`4/4 w, 4/4 s, 0/2 FP`** |
| **S3a Homonym FP** | `13.3%` → **`6.9%` (−48%)** | `13.5%` → **`2.7%` (−80%)** | `16.8%` → **`8.7%` (−48%)** |
| **S3b Forced Distractors** | **`2/2`** | **`2/2`** | **`2/2`** |
| **S3c Polarity FP** | `27.7%` → **`7.8%` (−72%)** | `4.5%` → **`0.0%` (−100%)** | `36.0%` → **`10.7%` (−70%)** |
| **S3d Loop Break (`loop2`)** | `8990→5739r` (`0→1752c`) | `loop1`: `4541→3958r` | `4889→1007r` (**−79%**) |
| **Boilerplate Echoes (`TRIGGER:/FIX:`)** | **`0`** | **`0`** | **`0`** |

- **Per-model notes:**
  - **`Qwen4-35B-A3B`:** Best everyday balance (`6/8` on `4_hybrid_universal`, `4/4` post-walk solve); keep `max_tokens >= 3500` so reasoning does not truncate. Still eagerly walks irrelevant links (`2/2` FP).
  - **`Mistral-5-Nano`:** Only model hitting a perfect `4/4` walk, `4/4` solve, `0/2` false walks under `W4_universal_gated` and strong deadlock loop compression (`−79%`). Handles closing `[/THINK]` continuation tags cleanly in `callosa/proxy.py`.
  - **`Inkling-2-Mini`:** Lowest false-alarm rates (`2.7%` homonym, `0.0%` polarity). Because its thought clauses are terse fragments, `T1=0.45 / T2=0.35` only triggered on `3/8` S1 tasks — lower to `tier1_tau_inject = 0.35`, `tier2_tau_inject = 0.20` if running Inkling exclusively.

---

## Quick Start

```bash
git clone https://github.com/localstack-ai/callosa.git
cd callosa
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,thalamus]"
```

Run the full unit + integration test suite:

```bash
pytest -v
```

### Enable the `v2.0.0` Neural Thalamus Cascade (CPU-Only, 0 VRAM)

Download the two release assets from the `v2.0.0` release page (verified against `SHA256SUMS.txt`):
- `tier1_nano_int8.zip` (`174 MB`) — INT8 ONNX dual-head cross-encoder
- `qwen3-0.6b-Q8_0.gguf` (`610 MB`) — Qwen3-0.6B `Q8_0` distiller (requires `llama-server` on `PATH` or `tier2_llama_server_bin` set; falls back to `llama-cpp-python` if installed)

Place them under `thalamus_training/downloads/` (or set `CALLOSA_THALAMUS_TIER1_BUNDLE` / `CALLOSA_THALAMUS_TIER2_GGUF`), then load [`configs/neural_thalamus.toml`](./configs/neural_thalamus.toml):

```bash
callosa ui --config configs/neural_thalamus.toml
```

Supported `[thalamus]` modes:
- `"off"` *(default in `configs/default.toml`)* — Zero extra dependencies or overhead; classic heuristic gate.
- `"shadow"` — Runs Tier 1 asynchronously and emits additive `thalamus_*` telemetry without changing decisions.
- `"tier1"` — Active INT8 ONNX gating (`~18 ms` p50 CPU).
- `"tier2"` — Standalone GGUF decision + distillation.
- `"cascade"` *(default in `configs/neural_thalamus.toml`)* — Tier 1 filters ~85–95% of scans in `~18 ms`; invokes Tier 2 `Q8_0` only on approved injects or loop streaks (`>= 2` after `clause >= 5`), with `tier2_literal_fallback = true`.

---

## Connecting Locira & LLM Backends

### 1. Locira Memory Backend (`[locira]`)
Callosa supports `backend = "auto" | "http" | "sqlite"`:
- **Live HTTP/MCP + 3D Brain UI:** Run `locira ui` (default `http://127.0.0.1:8777`). Callosa auto-discovers `~/.locira/ui-runtime.json` (respecting `LOCIRA_HOME` and `CALLOSA_LOCIRA_URL`), sends `X-Locira-Layers`, and emits live telemetry pulses plus two-level outcome attribution (`locira_report_outcome` via `/mcp`).
- **Direct Read-Only SQLite WAL:** Point `permanent_db_path` and `project_db_path` (or `CALLOSA_PERMANENT_DB` / `CALLOSA_PROJECT_DB`) at SQLite WAL stores for sub-5 ms `?mode=ro` scans.
- **Standalone Demo Brain:** `callosa init-demo-brain --db ./.locira/demo_memory.db`

### 2. Mode A — Local KV-Preserved Streaming (`llama-server` / vLLM)
```bash
callosa run "Plan a zero-downtime migration to drop legacy_token from users" \
  --arm 3 \
  --config configs/neural_thalamus.toml \
  --transport local_kv \
  --endpoint http://127.0.0.1:8080/v1/completions \
  --model local \
  --db ./.locira/demo_memory.db
```

### 3. Mode B — Universal Chat APIs (`b1` & `b2`)
Set `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `ANTHROPIC_API_KEY`:

```bash
# Mode B1 (visible reasoning_content stream)
callosa run "Audit our webhook retry worker before increasing concurrency" \
  --transport universal_api \
  --submode b1 \
  --endpoint https://openrouter.ai/api/v1/chat/completions \
  --model deepseek/deepseek-r1 \
  --db ./.locira/demo_memory.db
```

---

## Configuration Profiles

- [`configs/neural_thalamus.toml`](./configs/neural_thalamus.toml) — **`v2.0.0` Universal Neural Thalamus profile** (`mode = "cascade"`, `tier1_tau_inject = 0.45`, `tier2_tau_inject = 0.35`, `loop_min_clause = 5`, `tier2_literal_fallback = true`, `inner_voice_format = "conversational"`, `inner_voice_prompt_mode = "universal_gated"`).
- [`configs/default.toml`](./configs/default.toml) — Heuristic-only default (`thalamus.mode = "off"`, `echo_inner_voice_downstream = false`, `whisper_max_tokens = 320`, `cooldown_tokens = 150`, `tau_amyg = 0.80`, `tau_neocortex = 0.54`).
- [`configs/long_form.toml`](./configs/long_form.toml) — Tuned for long-form derivations & research synthesis.

Environment overrides supported by `CallosaConfig.load()`:
`CALLOSA_PERMANENT_DB`, `CALLOSA_PROJECT_DB`, `CALLOSA_LOCIRA_URL`, `CALLOSA_LOCIRA_BACKEND`, `CALLOSA_THALAMUS_MODE`, `CALLOSA_THALAMUS_TIER1_BUNDLE`, `CALLOSA_THALAMUS_TIER2_GGUF`, `CALLOSA_THALAMUS_TIER2_URL`, `CALLOSA_THALAMUS_LLAMA_SERVER_BIN`.

---

## Hermes Integration (Live Interactive Use)

No upstream edits to Hermes (`~/.hermes/hermes-agent`) are required. Point Hermes at the Callosa proxy in `~/.hermes/config.yaml`:

```yaml
model:
  default: Qwen4-35B-A3B-Unbound
  provider: callosa-proxy
  base_url: http://127.0.0.1:8790/v1
  api_mode: chat_completions

agent:
  reasoning_effort: medium
  max_turns: 60

memory:
  memory_enabled: true
  provider: locira
  locira_sync_turns: false
  prefetch_spill_enabled: false
```

Keep `proxy.enable_upfront_in_proxy = false`, `proxy.echo_inner_voice_downstream = false`, and `proxy.cache_prompt = true` on the Callosa side. Toggling routing in Callosa Studio (`callosa ui`) backs up `config.yaml.callosa.bak` automatically.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `callosa ui [--config PATH]` | Starts Callosa Studio web UI & OpenAI-compatible cognitive proxy (`127.0.0.1:8788`). |
| `callosa init-demo-brain --db PATH` | Creates a Locira-compatible SQLite WAL database with sample memories and causal edges. |
| `callosa run PROMPT [OPTIONS]` | Runs a single task (`--arm 0..4`, `--transport local_kv\|universal_api\|mock`, `--brains permanent,project`). |
| `callosa chat [OPTIONS]` | Interactive multi-turn REPL preserving `WorkingMemory` across turns. |
| `callosa bench [OPTIONS]` | Deterministic 5-arm ablation runner (`Suites 1–4`, McNemar exact $p$-values, bootstrap CIs). |
| `callosa hermes-bench [OPTIONS]` | Retained optional 3-arm Hermes harness (scorecards removed from `BENCHMARK.md` in `v2.0.0`). |
| `callosa trace PATH` | Pretty-prints a recorded `traces/<run_id>.jsonl` file. |

---

## Repository Structure

```text
callosa/
├── BENCHMARK.md                   # v2.0.0 OOD + 3-model benchmark report & repro guide
├── configs/
│   ├── neural_thalamus.toml       # v2.0.0 Universal Neural Thalamus cascade profile
│   ├── default.toml               # Heuristic default (thalamus.mode = "off")
│   └── long_form.toml             # Long-form reasoning & derivation profile
├── callosa/
│   ├── thalamus.py                # CPU-only Tier 1 ONNX + Tier 2 GGUF coordinator (shared backends)
│   ├── proxy.py                   # OpenAI-compatible streaming proxy + [THINK] & W4 hint stripping
│   ├── prompts.py                 # Inner-voice headers including W4 universal_gated
│   ├── verbs.py                   # Inline [walk #id] / distilled & conversational formatters
│   ├── config.py                  # TOML + env configuration models (incl. [thalamus])
│   ├── gate.py                    # Threshold-normalized MetacognitiveGate + dedup
│   ├── gui_server.py              # Callosa Studio HTTP/SSE server & TOML serializer
│   ├── hermes_bridge.py           # Surgical Hermes profile routing helper
│   ├── locira_bridge.py           # Dual HTTP/MCP + sub-ms indexed SQLite walk bridge
│   ├── monitor.py                 # Clause boundary buffer + code/heredoc guard
│   ├── runtime.py                 # Arm 0-4 orchestrator + Cognitive Council
│   ├── attribution.py             # JSONL trace logger + Mastery Gate feedback
│   └── working_memory.py          # Bounded PFC state + entity_anchors extraction
├── thalamus_training/             # Training pipeline, multi-model eval harness & HTML report builder
├── bench/                         # Retained optional CLI benchmark runners
└── tests/
    ├── test_thalamus.py           # v2.0.0 Neural Thalamus, W4, config round-trip & proxy tests
    ├── test_proxy.py              # Proxy routing, inner voice, dedup, cues & metering tests
    ├── test_callosa.py            # Gate, curiosity filter, inner voice & bracket verb tests
    ├── test_gui_server.py         # Callosa Studio API & static asset tests
    ├── test_locira_integration.py # Live ephemeral Locira HTTP/MCP/WAL tests
    └── test_hermes_bench.py       # Unit tests for optional bench/hermes_bench runner
```

---

## License

> Required Notice: Copyright 2026 Kurt Laughton (https://github.com/localstack-ai/callosa)

Callosa is dual-licensed:

- **Noncommercial & Hobbyist Use (Free):** Licensed under the [**PolyForm Noncommercial License 1.0.0**](./LICENSE) (`PolyForm-Noncommercial-1.0.0`). Personal projects, hobbyist use, research, education, and noncommercial organizations may use, modify, and distribute Callosa free of charge under those terms (preserving the `Required Notice:` in [`NOTICE`](./NOTICE)).
- **Commercial Use:** Any commercial use requires a separate commercial license from **Kurt Laughton**. For commercial licensing inquiries, contact **kurt@apex-outpost.com**.

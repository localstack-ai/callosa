# Callosa (`v1.0`)

**Stream-Interleaved Subconscious Memory Control and Multi-Brain Reasoning for Any Frozen LLM.**

> **Companion Brain Engine:** [Locira](https://github.com/localstack-ai/locira) (`v1.1+`)

---

## Thesis

[Locira](https://github.com/localstack-ai/locira) keeps learned experience outside static weights inside a neuroanatomically organized, Mastery-Gated, bi-temporal memory engine (`1–11 ms` CPU recall). Yet today, most LLM integrations treat external memory like a passive filing cabinet: one upfront `recall()` call dumps a brief into the prompt, and the model reasons alone from there.

**Callosa** (named after the *corpus callosum*, the high-bandwidth tract uniting separate brain hemispheres) is a **model-agnostic Cognitive Runtime** that places Locira **inside the live thinking stream** of *any* frozen LLM — local or cloud. While the LLM thinks inside `<think>...</think>`, Callosa runs a dual-channel loop:

1. **Conscious Cognitive Verbs (`<brain op="..." />`):** The model can pause mid-thought to navigate Locira's associative graph (`walk`), inspect bi-temporal belief evolution (`lineage`), surface contradictions (`tensions`), query scoped regions (`recall`), bridge sub-brains (`bridge`), or update structured working memory (`scratchpad`).
2. **Subconscious Associative Monitor:** Callosa listens continuously to completed thought clauses, grounds pronouns using active `WorkingMemory.entity_anchors`, and runs a threshold-normalized **Metacognitive Interrupt Gate** ($\rho(m^\star) \ge 1.0$). Whenever reasoning drifts toward a known **Amygdala** hazard, matches a graduated **Basal Ganglia** (`3/3`) playbook, or collides with a superseded rule, Callosa splices a compact `<intuition>` whisper mid-stream — solving the *Metacognition Trap* where a model fails to query memory because it does not know what it forgot.

```mermaid
flowchart LR
    LLM["Frozen LLM (Any Local or Cloud Model)"] -->|"Live Thought Stream (&lt;think&gt; clauses)"| MON["Subconscious Monitor (Locira CPU Recall)"]
    LLM -->|"Explicit Verbs: recall / walk / lineage / bridge"| VERB["Cognitive Verb Interpreter"]
    MON -->|"Candidate Hits + Epistemic Scores"| GATE["Metacognitive Interrupt Gate"]
    GATE -->|"&lt;intuition&gt; Micro-Whisper (KV-Preserved)"| LLM
    VERB -->|"&lt;mem&gt; Graph &amp; Lineage Results"| LLM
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

- [`configs/default.toml`](./configs/default.toml) — Default balanced profile (`backend = "auto"`, gate thresholds, cooldowns, `max_tokens = 4096`).
- [`configs/long_form.toml`](./configs/long_form.toml) — Tuned for long-form derivations & research synthesis (`cooldown_tokens = 180`, `whisper_max_tokens = 180`, `max_tokens = 16384`).

Pass any profile via `--config configs/long_form.toml`.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `callosa init-demo-brain --db PATH` | Creates a Locira-compatible SQLite WAL database with sample multi-region memories and causal edges. |
| `callosa run PROMPT [OPTIONS]` | Executes a single task through the Callosa runtime (`--arm 0..4`, `--transport local_kv\|universal_api\|mock`, `--brains permanent,project`). |
| `callosa chat [OPTIONS]` | Interactive multi-turn REPL preserving `WorkingMemory` across turns. |
| `callosa bench [OPTIONS]` | Runs the 5-arm ablation benchmark across `Suites 1–4`, verifies non-telegraphing pre-checks, computes McNemar exact $p$-values & bootstrap 95% CIs (`H1`–`H5`), and writes `SCORECARD.md`. |
| `callosa trace PATH` | Pretty-prints a recorded `traces/<run_id>.jsonl` file. |

---

## Repository Structure

```text
callosa/
├── configs/
│   ├── default.toml               # Default runtime, gate, and transport configuration
│   └── long_form.toml             # Long-form reasoning & derivation profile
├── callosa/
│   ├── attribution.py             # JSONL trace logger + two-level Mastery Gate feedback
│   ├── cli.py                     # CLI entrypoint (`callosa`)
│   ├── config.py                  # TOML + environment configuration models
│   ├── gate.py                    # Threshold-normalized MetacognitiveGate + topic dedup
│   ├── locira_bridge.py           # Dual HTTP/MCP + read-only SQLite WAL bridge & 3D telemetry
│   ├── models.py                  # Core Pydantic data models
│   ├── monitor.py                 # Clause boundary buffer + entity-grounded scan query builder
│   ├── prompts.py                 # Stream-conditioning header + conscious verb guide
│   ├── runtime.py                 # Arm 0–4 orchestrator + Cognitive Council (Arm 4)
│   ├── verbs.py                   # Lenient <brain .../> parser & <intuition>/<mem> formatters
│   ├── working_memory.py          # Bounded PFC state + entity_anchors extraction
│   └── transport/
│       ├── base.py                # Async TransportAdapter protocol
│       ├── local_kv.py            # Mode A KV-preserved completions adapter
│       ├── universal_api.py       # Mode B1 / B2 chat completions adapter
│       └── mock.py                # Deterministic streaming simulator for CI
├── bench/
│   ├── runner.py                  # 5-arm benchmark runner + pre-check gates + H1-H5 scorecard
│   ├── stats.py                   # Exact paired McNemar test + bootstrap CI + percentiles
│   ├── flashy_brain_demo.py       # Executable Before/After domain-brain demo
│   ├── showcase_eval.py           # Executable trap & multi-hop showcase eval
│   └── suites/                    # Suites 1-4 (Traps, Multi-Hop, Cross-Brain, Distractors)
└── tests/
    ├── test_callosa.py            # Unit tests for gate, grounding, verbs, attribution, and 5-arm suite
    └── test_locira_integration.py # Live ephemeral Locira HTTP/MCP/WAL end-to-end integration tests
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

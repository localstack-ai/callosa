<p align="center">
  <strong>THE FRONTIER OF AI REASONING &amp; MEMORY</strong>
</p>

<p align="center">
  <img src="assets/logo.png" alt="Callosa Logo" width="112" />
</p>

<h1 align="center">Callosa v2.1</h1>

<p align="center">
  <strong>Locira Companion App — Stream-Interleaved Metacognitive Memory Control Plane &amp; CPU-Only Neural Thalamus</strong><br />
  <em>Zero-VRAM Two-Tier Gating (ONNX INT8 + Qwen3-0.6B Q8_0), First-Person Inner Voice &amp; Dual Web Studio</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-Single_Binary-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust Single Binary" />
  <img src="https://img.shields.io/badge/OpenAI-Compatible_Proxy-10a37f?style=flat-square" alt="OpenAI Compatible Proxy" />
  <img src="https://img.shields.io/badge/Neural_Thalamus-CPU--Only_0_VRAM-22c55e?style=flat-square" alt="Neural Thalamus CPU-Only 0 VRAM" />
  <img src="https://img.shields.io/badge/Memory-Locira_Companion-38bdf8?style=flat-square" alt="Locira Companion" />
  <img src="https://img.shields.io/badge/Release-v2.1.0-7a78ff?style=flat-square" alt="Release v2.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-f59e0b?style=flat-square" alt="License: PolyForm Noncommercial 1.0.0" /></a>
</p>

> **Companion App for [Locira](https://github.com/localstack-ai/locira):** Callosa connects directly to your running Locira cognitive memory server (`http://127.0.0.1:8777`) and turns your saved Locira brains into a real-time mid-`<think>` inner voice for any local LLM. Install [Locira](https://github.com/localstack-ai/locira) first to build and manage your memory brains.

---

## The Problem Callosa Solves: The Metacognition Trap

Every modern memory system for LLMs suffers from **The Metacognition Trap**:

- **Upfront RAG guesses too early.** Before the model starts reasoning, a single retrieval call guesses what might matter from the user prompt alone. Critical constraints often only become relevant three reasoning steps later, when an intermediate hypothesis collides with a production hazard, schema invariant, or learned rule.
- **Tool-only memory fails on blind spots.** Giving an agent a `memory_search` tool assumes the model *knows what it doesn't know*. When an LLM is confident in a subtle mistake inside `<think>`, it never pauses to query memory—and it drives straight into the trap.

**Callosa eliminates both failure modes by moving memory retrieval inside the live reasoning stream.** Acting as an OpenAI-compatible control plane between your agent, your local or LAN inference engines, and [Locira](https://github.com/localstack-ai/locira), Callosa runs a dual-channel loop *while the model thinks*:

1. **Subconscious Associative Monitor:** Continuously segments completed clauses in `reasoning_content` / `reasoning` / `<think>`, grounds vague pronouns (`"drop it now"`) with active entity anchors from `WorkingMemory`, and evaluates a threshold-normalized **Metacognitive Interrupt Gate**. When an urgent warning or graduated rule crosses $\rho(m^\star) \ge 1.0$, Callosa pauses generation at a clean boundary, splices an `<intuition>` block mid-thought, and resumes seamlessly.
2. **Conscious `<brain/>` Verbs:** Lets reasoning models deliberately pause generation mid-thought with self-closing XML tags (`recall`, `walk`, `lineage`, `tensions`, `bridge`, `scratchpad`) to traverse causal graphs or resolve contradictions before committing to an answer or tool call.

### Why Local Open-Weight Models Win Here

Closed cloud reasoning APIs hide or cryptographically sign chain-of-thought traces, forcing memory systems to fall back to coarse turn boundaries. **Local and self-hosted reasoning models** (`vLLM`, `Radiance`, `llama-server`, `Ollama`, `LM Studio`, `TabbyAPI`) expose raw `<think>` / `reasoning_content` token streams and native prefix continuation (`prefix: true` + `cache_prompt: true`), letting Callosa splice sub-second associative interrupts directly into KV-cached reasoning—and automatically fall back to `bounded` continuation when an endpoint doesn't support assistant prefixes.

| Architecture | When Memory Fires | Catches Mid-Thought Blind Spots? | Preserves Local KV Prefix? | Zero-Config Proxy Integration? |
| :--- | :--- | :--- | :--- | :--- |
| **Upfront RAG** | Once, before generation | No — blind to mid-derivation pivots | Yes (static prefix) | Varies |
| **Tool-Only Memory** | Only if the model asks | No — fails on confident mistakes | Turn restart per tool call | Requires agent prompt/tool wiring |
| **Callosa v2.1** | **Continuous subconscious scan + conscious `<brain/>` verbs** | **Yes — splices `<intuition>` & `<mem>` mid-`<think>`** | **Yes (`prefix: true` + `cache_prompt: true` with `bounded` fallback)** | **Yes — point any OpenAI client at `http://127.0.0.1:8790/v1`** |

---

## Architecture: Dual-Channel Metacognitive Loop

```mermaid
flowchart LR
    AGENT["Any OpenAI-Compatible Agent<br/>(Hermes, OpenCode, Cursor, Custom)"] -->|"POST /v1/chat/completions"| PROXY["Callosa v2.1 Proxy<br/>(Clean-Room Rust)"]
    PROXY <-->|"KV-Preserved Prefix / Bounded Stream"| LLM["Local &amp; LAN LLMs<br/>(vLLM, llama-server, Ollama, Radiance)"]
    PROXY -->|"Clause Stream + Entity Anchors"| MON["Subconscious Monitor &amp;<br/>Mimicry Sanitizer"]
    MON -->|"POST /v1/recall"| LOCIRA["Locira HTTP Brains<br/>(Mounted Brains &amp; Graph)"]
    LOCIRA -->|"Candidates + Brain Region"| GATE["Threshold-Normalized<br/>Metacognitive Gate (ρ ≥ 1.0)"]
    GATE -->|"&lt;intuition&gt; Splice"| LLM
    PROXY <-->|"Conscious &lt;brain/&gt; Verbs<br/>(recall / walk / lineage / bridge)"| LOCIRA
    GATE & PROXY -->|"Live Telemetry &amp; SSE"| UI["Dual Web Studio<br/>(/studio &amp; Classic /) "]
```

### Key Control-Plane Mechanisms

- **Threshold-Normalized Gate (No Cross-Region Masking):** Evaluates normalized salience $\rho(m) = \frac{S(q_t, m) \cdot w_{\text{trust}} \cdot p_{\text{region}} \cdot b_{\text{conflict}}}{\tau_{r(m)} \cdot \text{scale}} \ge 1.0$ across `(brain, id)` pairs so urgent `amygdala` hazards and active rule conflicts interrupt before lower-priority `hippocampus` matches without being masked by raw cosine similarity.
- **Mimicry & Loop Immunity:** Streaming depth-tracking XML sanitization (`StreamXmlStripper`) strips model-hallucinated `<intuition>`, `<mem>`, and `<differential>` blocks (even split byte-by-byte across chunks, dual `reasoning`/`reasoning_content` keys, or inline `<think>` blocks) while deduplicating repeated `<brain/>` verbs per turn.
- **Safe Client Cancellation:** Dropping a downstream SSE client connection immediately aborts upstream token generation and in-flight Locira recall tasks via `tx.closed()` and RAII `ScanTask` guards.

---

## Screenshots

### Callosa Studio — Dark Mode (`/studio`)
<p align="center">
  <img src="assets/screenshot-studio-dark.png" alt="Callosa Studio Dark Mode Overview" width="100%" />
</p>

### Callosa Studio — Light Mode (`/studio`)
<p align="center">
  <img src="assets/screenshot-studio-light.png" alt="Callosa Studio Light Mode Overview" width="100%" />
</p>

### Callosa Studio — Zero-CLI Settings & 7-Lobe Gate Tuning
<p align="center">
  <img src="assets/screenshot-studio-settings.png" alt="Callosa Studio Settings and Gate Tuning" width="100%" />
</p>

### Classic Telemetry UI (`/`) — With One-Click Studio Switcher
<p align="center">
  <img src="assets/screenshot-classic.png" alt="Callosa v2.1 Classic Telemetry UI" width="100%" />
</p>

---

## Core Capabilities

- **Zero-CLI Network Auto-Discovery:** Sweeps `127.0.0.1`, active private `/24` LAN subnets, ARP neighbors, and manual endpoints concurrently for OpenAI-compatible servers (`vLLM`, `Radiance`, `llama-server`, `LM Studio`, `TabbyAPI`), Ollama (`/api/tags`), and Locira (`/v1/brains`).
- **Multi-Model Registry & Routing:** Exposes all discovered local/LAN models on `GET /v1/models` and routes incoming requests to the matching upstream host (falling back to the configured default model for `local`/`default`/`auto`).
- **Pure Locira Companion:** Connects cleanly over HTTP (`/v1/brains`, `/v1/recall`, `/v1/viewer/items`, `/v1/viewer/edges`, `/v1/beliefs`, `/v1/telemetry/event`). When Locira is offline or no brains are mounted, Callosa stays online seamlessly in transparent pass-through mode.
- **Dual Embedded UIs:** Includes **Callosa Studio** (`/studio`, featuring light/dark themes, live activity filters, model/brain managers, and full settings) and the **Classic Telemetry UI** (`/`, with a **✦ Callosa Studio** switcher button).
- **Live Rebinding & Atomic Persistence:** Edit bind host, proxy port, presets (`Quiet` / `Balanced` / `Active`), continuation mode, and 7-lobe thresholds live in the GUI—saved atomically to `~/.config/callosa/state.json` (with automatic migration from `~/.config/callosa-next/state.json`).
- **Production Proxy Hardening:** Raw byte-stream forwarding (split multi-byte UTF-8 safe), `64 MiB` request limit for large contexts and base64 vision payloads, `usage` preservation on `stream: false`, tool-call index guards, and `[THINK]`/`[/THINK]` continuation support alongside `<think>`/`</think>`.
- **Smart CPU-Only Memory Filter (`v2.1`, Zero GPU VRAM):** Runs a tiny `~18 ms` CPU bouncer (`174 MB` ONNX) plus an optional mini writer (`610 MB` `Qwen3-0.6B` on CPU) that boils long saved notes down into one natural sentence — without stealing a single megabyte of your GPU's VRAM.
- **Natural Inner Voice & On-Demand Deep Recall:** Memories read like the AI's own quiet thought instead of clunky pasted docs (`0` leaked `TRIGGER:/FIX:` headers across 250+ test runs), and the AI can pull linked details mid-thought (`[walk #ID]`) only when it actually needs them.

---

## Real-World Results: What Callosa Actually Does

You don't need to read a research paper to see the payoff. We tested Callosa `v2.1` live across three completely different local models (`Qwen4-35B-A3B`, `Inkling-2-Mini`, and `Mistral-5-Nano`) plus thousands of held-out memory checks on CPU:

- **Catches hidden traps the AI misses on its own:** Without Callosa, models solved just **`0–1 / 8`** trap tasks. With Callosa's inner voice, they jumped to **`5–6 / 8`** (and up to **`8 / 8`** on `Mistral-5-Nano`).
- **Cuts annoying false alarms:** Compared to simple keyword matching, the CPU Neural Thalamus cuts wrong-topic alarms by **`48%–80%`** and stops nagging the AI when it's already doing the right thing (**`70%–100%`** fewer redundant reminders). On held-out offline checks, wrong-topic noise dropped to **`0.0%`**.
- **Breaks "overthinking loops" so the AI actually finishes:** Cuts wasted loop reasoning by up to **`79%`** on `Mistral-5-Nano` (`4,889 → 1,007` characters) and rescues `Qwen4-35B` from getting stuck with a `0`-character answer to delivering a complete **`1,752`-character** response.
- **Fast, safe, and zero GPU VRAM:** The fast filter takes **`18 ms`** on CPU (`0` VRAM), all **`6 / 6`** intentionally bad distractor memories were cleanly ignored, and **`0`** template headers leaked into model answers across `250+` runs.

| What Happens During Reasoning | Without Callosa / Old Keyword Filter | With Callosa v2.1 (CPU-Only, 0 VRAM) |
| :--- | :--- | :--- |
| **Hidden traps the AI would miss** | `0–1 / 8` solved (bare model) | **`5–6 / 8`** solved across all 3 models (up to `8 / 8` on Mistral-5) |
| **Wrong-topic reminders** *(same word, wrong meaning)* | Frequent interruptions | **`48%–80%` fewer** live (`0.0%` wrong-topic noise offline) |
| **Redundant nagging** *(AI is already doing it right)* | Repeats warnings anyway | **`70%–100%` fewer** redundant reminders |
| **Overthinking / stuck in a loop** | Spins endlessly or gives `0` answer | Cuts Mistral-5 loops **`−79%`** (`4,889 → 1,007` chars); rescues Qwen4 (`0 → 1,752` chars) |
| **Follows linked details only when useful** | Never pulls extra context (or echoes noise) | **`4 / 4` walks & `4 / 4` solves** on Mistral-5 (`0 / 2` bogus walks) |
| **Intentionally bad distractor notes** | Risks derailing the AI | **`6 / 6` ignored** cleanly (`0` boilerplate header leaks) |
| **Filter accuracy & speed** *(held-out CPU tests)* | `0.21–0.38` F1 (keyword gate) | **`2×–3.3×` more accurate** (`0.62–0.81` F1; `18 ms` fast CPU filter, `0` VRAM) |

**Turn it on:** The [one-line installer](#1-install--run) sets everything up automatically. Already installed? Open Callosa Studio (`/studio` → **Settings**) and pick the **Neural Thalamus** preset — it auto-detects models saved in `~/.local/share/callosa/models/`. Download weights directly from the [`v2.1.0` GitHub Release](https://github.com/localstack-ai/callosa/releases/tag/v2.1.0). *(Tip: if you only run `Inkling-2-Mini`, lower the sensitivity thresholds to `0.35` / `0.20` for more frequent reminders.)*

> Want the full numbers, per-model Round 1 → Round 2/3 breakdowns, and interactive charts? See [`BENCHMARK.md`](./BENCHMARK.md) and [`thalamus_training/reports/neural_thalamus_benchmark_report.html`](./thalamus_training/reports/neural_thalamus_benchmark_report.html).

---

## Tested Reference Stack & Compatible Engines

### Verified Reference Stack

- **Model:** `Qwen4-35B-A3B`
- **Inference Container:** **Radiance** (`stilldeadcode/radiance`)
- **Agent:** **Hermes Agent** *(more tested agents & benchmarks coming soon)*
- **Memory Backend:** **Locira** (multi-brain HTTP runtime)

### Supported Inference Engines

| Engine / Runtime | Default Port(s) | Discovery | Callosa v2.1 Compatibility & Notes |
| :--- | :--- | :--- | :--- |
| **Radiance** *(container)* | `8000` / `9000` | Auto on `:8000` *(add `:9000` in Settings)* | **Tested & Verified** (`Qwen4-35B-A3B` + Hermes Agent); OpenAI `/v1/chat/completions`, raw reasoning streams, `auto` continuation |
| **vLLM** | `8000` | Auto-discovered | **Compatible** — OpenAI API, `reasoning_content`, PagedAttention KV prefix caching |
| **SGLang** | `30000` / `8000` | Auto on `:8000` *(add `:30000` in Settings)* | **Compatible** — RadixAttention prefix caching + `reasoning_content` streaming |
| **llama.cpp (`llama-server`) / `ik_llama.cpp`** | `8080` | Auto-discovered | **Compatible** — Native `cache_prompt: true` + `reasoning_content` / `<think>` streams |
| **Ollama** | `11434` | Auto-discovered (`/api/tags` + `/v1/models`) | **Compatible** — OpenAI proxy endpoint; automatically uses `bounded` fallback if assistant prefix is unsupported |
| **LM Studio** | `1234` | Auto-discovered | **Compatible** — Local OpenAI server with `reasoning_content` + `auto` continuation fallback |
| **Apple Silicon (`oMLX` / `mlx-lm`)** | `8000` / `8080` | Auto-discovered | **Compatible** — OpenAI endpoint on unified memory (`oMLX` adds multi-request KV prefix caching) |
| **TabbyAPI (ExLlamaV2/V3) & KoboldCpp** | `5000` / `5001` | Auto-discovered | **Compatible** — OpenAI `/v1/chat/completions` streaming with `auto` fallback |
| **TensorRT-LLM & KTransformers** | `8000` / custom | Auto on `:8000` or Manual URL | **Compatible** — High-throughput NVIDIA & hybrid MoE serving via OpenAI-compatible endpoints |
| **Routers & Cloud APIs** *(llama-swap, LiteLLM, OpenRouter, etc.)* | Custom / HTTPS | Manual URL + API Key in Settings | **Compatible** — Works via `bounded` continuation (or transparent pass-through when CoT is hidden/opaque) |

**How compatibility works:** Any server speaking OpenAI `/v1/chat/completions` (SSE or non-streaming) works with Callosa. Full mid-thought splicing requires visible reasoning tokens (`delta.reasoning_content`, `delta.reasoning`, or `<think>...</think>`); `continuation_mode: "auto"` tries KV-preserved prefix continuation first and falls back transparently to `bounded` continuation if an engine doesn't accept assistant prefixes.

**Compatible Agents:** Verified with **Hermes Agent** — also works with **OpenCode**, **Cursor**, **Cline / Roo Code**, **Aider**, and any OpenAI-compatible client pointed at `http://127.0.0.1:8790/v1`, with more native agent integrations coming soon.

---

## Quick Start

### 1. Install & Run

**Option A — One-Line Install *(Recommended, Linux x86_64)*:**

```bash
# Installs Callosa v2.1.0 + the fast 18 ms CPU memory filter (174 MB, 0 GPU VRAM)
curl -fsSL https://raw.githubusercontent.com/localstack-ai/callosa/main/install.sh | bash
callosa
```

Want the optional `610 MB` CPU sentence writer (`Qwen3-0.6B Q8_0`) too?

```bash
curl -fsSL https://raw.githubusercontent.com/localstack-ai/callosa/main/install.sh | bash -s -- --with-tier2
```

*(Skip model downloads with `--binary-only`. All downloads are SHA-256 verified against `SHA256SUMS.txt`, and existing configs are never overwritten.)*

**Option B — Direct Download *(GitHub Releases)*:**

Download prebuilt binaries and Neural Thalamus CPU models directly from [**Callosa `v2.1.0` Release**](https://github.com/localstack-ai/callosa/releases/tag/v2.1.0):
- `callosa-v2.1.0-linux-x86_64` — standalone Rust binary
- `tier1_nano_int8.zip` (`174 MB`) — fast `18 ms` CPU filter (`0` GPU VRAM)
- `qwen3-0.6b-Q8_0.gguf` (`610 MB`) — optional CPU sentence writer
- `SHA256SUMS.txt` — verify with `sha256sum -c --ignore-missing SHA256SUMS.txt`

**Option C — Build from Source *(Linux, macOS, Windows)*:**

```bash
cargo install --git https://github.com/localstack-ai/callosa.git --tag v2.1.0 --locked
callosa
```

*(Or `git clone https://github.com/localstack-ai/callosa.git && cd callosa && cargo run --release`.)*

Callosa automatically:
1. Binds `0.0.0.0:8790` (accessible locally and across your LAN).
2. Discovers all running local/LAN inference servers and Locira brains.
3. Prints your **GUI URLs** and **Agent Base URL** in the terminal and opens the browser dashboard.

Optional CLI flags (all settings can also be edited and persisted in the GUI):

```bash
callosa --host 0.0.0.0 --port 8790 --no-open --config ~/.config/callosa/state.json
```

### 2. Point Any Agent at Callosa

Any OpenAI-compatible client works immediately with `Base URL: http://127.0.0.1:8790/v1` (placeholder key: `callosa`, with backwards compatibility for `callosa-next`):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8790/v1"
export OPENAI_API_KEY="callosa"

curl http://127.0.0.1:8790/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer callosa" \
  -d '{"model":"default","messages":[{"role":"user","content":"Hello"}]}'
```

<details>
<summary><strong>Hermes, OpenCode, and Cursor / Cline Configuration Examples</strong></summary>

**Hermes (`~/.hermes/config.yaml`):**
```yaml
model:
  provider: custom
  default: Qwen4-35B-A3B
  base_url: http://127.0.0.1:8790/v1
  api_key: callosa
```

**OpenCode (`opencode.json`):**
```json
{
  "provider": {
    "callosa": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8790/v1",
        "apiKey": "callosa"
      }
    }
  }
}
```

</details>

---

## Endpoints Reference

| Surface | Route | Purpose |
| :--- | :--- | :--- |
| **Web Studio** | `GET /studio` | Callosa Studio UI (Overview, Models, Memory, Activity, Settings, Light/Dark theme) |
| **Classic UI** | `GET /` | Single-page dark telemetry console with one-click Studio toggle |
| **OpenAI Proxy** | `GET /v1/models` | Aggregated model list across all discovered hosts |
| **OpenAI Proxy** | `POST /v1/chat/completions` | Cognitive-interleaved or pass-through chat completions (SSE + non-streaming + tools) |
| **OpenAI Proxy** | `POST /v1/completions`, `/v1/embeddings` | Transparent upstream pass-through |
| **Control & SSE** | `GET /api/status`, `GET /api/events` | Runtime status snapshot & live SSE cognitive event stream |
| **Control & Config** | `POST /api/rescan`, `/api/toggle`, `/api/brains`, `/api/preset`, `PUT /api/settings` | Zero-CLI live discovery, brain mounting, presets, and live port/host rebinding |

---

## Repository Layout & Tests

All production source code lives strictly in `src/` (zero `#[cfg(test)]` blocks). All test suites live in `dev/tests/` via `autotests = false`:

```text
callosa/
├── install.sh                  # One-line SHA-256 verified installer
├── Cargo.toml                  # Crate & binary manifest (`callosa` v2.1.0)
├── BENCHMARK.md                # OOD + 3-model Neural Thalamus benchmark report
├── assets/                     # Logo & UI screenshots
├── src/                        # PRODUCTION CODE ONLY
│   ├── lib.rs / main.rs        # CLI entrypoint & restartable Axum bind loop
│   ├── config.rs               # Validated settings, presets (incl. neural_thalamus) & migration
│   ├── discovery.rs            # Localhost + LAN /24 + ARP scanner & model registry
│   ├── locira.rs               # Pure HTTP Locira client (+ top_linked_neighbor hints)
│   ├── state.rs                # Shared AppState, activity bus & ThalamusManager
│   ├── proxy.rs                # Inner-voice, [THINK], bracket-verb & Neural Thalamus proxy
│   ├── api.rs                  # Axum router (UI assets, Control API, OpenAI Proxy API)
│   ├── cognitive/              # Monitor, XML stripper, gate, thalamus, verbs, prompts
│   ├── ui/                     # Classic UI (/)
│   └── ui-studio/              # Callosa Studio (/studio)
├── dev/                        # AUTOMATED TEST SUITES
│   └── tests/
│       ├── cognitive_tests.rs
│       ├── discovery_tests.rs
│       ├── proxy_tests.rs
│       ├── adversarial_tests.rs
│       └── thalamus_tests.rs
└── thalamus_training/          # Colab training notebooks, eval suite & HTML report
    ├── 01_data_factory_g4.ipynb ... 04_train_agent_lora.ipynb
    ├── integration/            # Standalone Python reference coordinator & tests
    ├── reports/                # Interactive HTML multi-model benchmark report
    ├── README.md / TECHNICAL_DOCS.md / TECHNICAL_DOCS_STE100.md
    └── *.py                    # Seed export, offline/live evaluators & report builder
```

Run all tests (`30` automated unit, proxy, discovery, adversarial, and Neural Thalamus tests):

```bash
cargo test
```

> **Python Runtime (`v2.0.0` / `v1.0`):** The Python Callosa runtime (including the `v2.0.0` Neural Thalamus port in `callosa/thalamus.py` and the original `v1.0` archive) is preserved cleanly on branch [`v1`](https://github.com/localstack-ai/callosa/tree/v1) and tag [`v1.0`](https://github.com/localstack-ai/callosa/releases/tag/v1.0).

---

## License

> Required Notice: Copyright 2026 Kurt Laughton (https://github.com/localstack-ai/callosa)

Callosa is dual-licensed:

- **Noncommercial & Hobbyist Use (Free):** Licensed under the [**PolyForm Noncommercial License 1.0.0**](./LICENSE) (`PolyForm-Noncommercial-1.0.0`). Personal projects, hobbyist use, research, education, and noncommercial organizations may use, modify, and distribute Callosa free of charge under those terms (preserving the `Required Notice:` in [`NOTICE`](./NOTICE)).
- **Commercial Use:** Any commercial use requires a separate commercial license from **Kurt Laughton**. For commercial licensing inquiries, contact **kurt@apex-outpost.com**.

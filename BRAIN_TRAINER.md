# Using Callosa Studio & Brain Trainer

A plain-English guide to running **Callosa Studio**, connecting your AI agents, training **100% offline Locira domain brains** with **Brain Trainer**, and tuning recall so saved knowledge fires reliably without false alarms.

---

## 1. How the Pieces Fit Together

| Service | Default URL | Role |
| :--- | :--- | :--- |
| **Callosa Proxy & Studio** | http://127.0.0.1:8790/studio | OpenAI-compatible proxy (`:8790/v1`) with CPU-only Neural Thalamus gating (`0` GPU VRAM) and the full Studio dashboard. |
| **Brain Trainer Backend & Standalone UI** | http://127.0.0.1:8795/ | Builds portable `.ctxpack` domain brains in an isolated sandbox using local notes and optional training-time web research. Proxied inside Callosa Studio under **Brain Trainer**. |
| **Locira Memory Server** | http://127.0.0.1:8777 | Stores brains, graph links, trust scores, and serves fast recall queries to Callosa. |

> **Isolation guarantee:** Brain Trainer runs every build inside its own isolated sandbox folder (or Docker container) and saves finished bundles to `Brains/custom/`. It never modifies your live `~/.locira/` brains unless you explicitly click **Install**.

---

## 2. Quick Start

### Start Callosa + Brain Trainer

```bash
# Foreground (starts Callosa :8790 + Brain Trainer :8795 together)
./start.sh

# Background / manage / enable autostart on boot
./start.sh -d                 # detached (logs in ~/.local/state/callosa/)
./start.sh --status           # show status, HTTP health & autostart
./start.sh --restart          # restart both services
./start.sh --stop             # stop both services
./start.sh --install-service  # install ~/.local/bin/callosa & enable systemd user units
```

Open:
- **Callosa Studio:** http://127.0.0.1:8790/studio (click **Brain Trainer** in the sidebar)
- **Standalone Brain Trainer:** http://127.0.0.1:8795/
- **Benchmark Report (`M0`–`M10`):** http://127.0.0.1:8790/trainer/report (or http://127.0.0.1:8795/report)
- **Recall & Gate Dial-In Report (`S0`–`S6`):** http://127.0.0.1:8790/trainer/dialin (or http://127.0.0.1:8795/dialin)

### Point Your Agent at Callosa

In **Overview**, copy the base URL (`http://127.0.0.1:8790/v1`), API key (`callosa`), and active default model — or pick a ready-made snippet for **OpenAI / curl**, **Hermes**, **OpenCode**, or **Cursor / Cline**.

---

## 3. Tour of Callosa Studio

Every button, switch, field, preset, filter, and stat has a **3-part floating tooltip** (Title, *What it does*, and *Effect*). Look for the small `?` badges on labels and hover or tab-focus any control.

- **Overview:** Proxy endpoint URLs, quick stats (models, hosts, brains, items, scan speed), live end-to-end **Test connection**, agent config snippets, and recent activity preview.
- **Models:** Every OpenAI-compatible or Ollama inference host found on localhost and your LAN. Click any model pill to set it as default.
- **Memory:** Connected Locira status, direct link to Locira's UI, and live mount/unmount toggles for every brain.
- **Brain Trainer:** Integrated page proxying `:8795` with **Simple 3-Step Mode**, **Advanced Power-User Mode**, live memory streaming, console logs, and the **Brains Library**.
- **Activity:** Live SSE stream of proxy requests, thought-clause scans, subconscious intuitions, conscious `[walk #ID]` / `<brain/>` verbs, config updates, and errors — with category filters.
- **Settings:** One-click presets plus full controls for Server, Network sweep, Cognitive loop, Neural Thalamus (CPU, 0 VRAM), Gate, Monitor, and per-lobe priorities/thresholds.
- **Sidebar & Top Bar:** Toggle **Cognitive Memory** (Active vs Pass-through), switch **Light/Dark** theme, **Rescan** your network, or jump to the **Classic UI** at `/`.

---

## 4. Training a Brain (Brain Trainer)

Brain Trainer supports **training-time internet research** while making sure the **finished `.ctxpack` brain works offline**.

### Simple Mode (Default — 3 Steps)

1. **Enter a topic** (or click a quick chip: `Coding`, `Math`, `Medicine`, `Physics`, `Ham Radio`).
2. **Confirm the LLM endpoint & model** (auto-discovered from your running servers; using the same model you run in Callosa gives pure self-learning).
3. **Pick a Training Style** and optionally paste or drag-and-drop `.txt`/`.md` notes, then click **Train Brain**:
   - **Fast** (~40 memories, ~2–4 min): Quick `M9` compact fact cards with Sleep off.
   - **Offline Mastery (Recommended — `M9`):** Compact standalone `pfc`/`neocortex` cards (`<= 1,020` chars) engineered for fast `<180 ms` ONNX reranking, zero `amygdala` bulk false-positive spam, hollow-pointer rewriting, and Sleep off to preserve fresh `trust=1.0`.
   - **Deep Research** (~180 memories, multi-cycle): Broad multi-query research using `M7_curiosity_dream` with graph linking and Sleep/Dream consolidation.

### Advanced Power-User Mode

Toggle **Advanced** in the top-right (Studio) or sidebar footer (Standalone) to unlock:

#### Sandbox & Agent Engine
- **Local Isolated Sandbox (Instant):** Zero setup; runs inside a jailed temporary run directory.
- **Docker + Pi Coding Agent:** Launches `@mariozechner/pi-coding-agent` inside a resource-capped container with the `pi-websearch-ext.mjs` extension and the `locira-brain-builder` skill. Build the image once with:
  ```bash
  docker build -t callosa-brain-trainer:latest brain_trainer/sandbox/
  ```
  *(Or click **Build Docker Image** directly inside Advanced Mode.)*

#### Training-Time Websearch
- **Allow Websearch:** Toggle off to train 100% from local pasted/dropped notes with zero outbound network calls.
- **Search Provider:**
  - `Auto Free (Wikipedia / EuropePMC / arXiv / DDG)` — works out of the box with no API key.
  - `SearXNG` (self-hosted URL), `Brave Search`, `Tavily`, or `Exa` (API key required; never saved inside exported brains).
- **Max Queries & Pages / Query:** Controls research breadth vs factual depth.

#### Memory Architecture
- **Training Method (`M1`–`M10`):**
  - `M9_scaled_error_driven_facts` *(Recommended Default)* — Most active recall in our 500-Q benchmark (`137` interrupts, `19` walks, `81–161 ms` reranking).
  - `M10_web_researched_mastery` — Researches live Wikipedia/EuropePMC/arXiv during training, distilled into 100% offline compact cards (`+6/-2` net lift, `22` walks, `88–155 ms` fastest).
  - `M4_error_driven` — Highest paired lift (`+13.1 pp`, `+5` net) by targeting blind spots directly.
  - `M2_atomic_facts` — Dense standalone fact & formula cards (`+9.7 pp`, `+4` net).
  - `M8_comprehensive_offline_mastery`, `M7_curiosity_dream`, `M6_callosa_native_hybrid`, `M5_graph_sleep`, `M3_trap_playbook`, `M1_raw_chunks` — Available for specialized workflows and experiments.
- **Target Memories & Temperature:** `0.1–0.25` keeps technical formulas, flags, and numbers exact.
- **Strict Anti-Pointer Rewriting ("No Hollow Pointers — Preserve Operational Links"):**
  - **Rewrites hollow stubs:** Phrases like *"check the docs"*, *"refer to the manual"*, *"see the chart"*, or bare reference URLs with no substance are rewritten into complete offline facts.
  - **Preserves operational links:** Real LAN IPs/ports (`http://192.168.1.x:8080`), local dashboards, API endpoints, online tools, lists, and feeds you actually need to visit are kept intact.
- **Link Hook → DeepRef Graph:** Adds `supports` edges so Callosa can pull deeper offline notes mid-thought via `[walk #ID]`.
- **Run Locira Sleep Consolidation:** Off by default for fresh reference brains (our 500-Q benchmark showed Sleep lowered initial trust from `1.00` to `0.94–0.97` on brand-new notes). Turn on when consolidating messy everyday logs or duplicates.

### Pipeline Stages

Every run streams progress live across 6 stages:
1. **Sandbox** — Sets up isolated workspace.
2. **Research** — Plans subtopics and collects local/web evidence.
3. **Distill** — Writes compact, standalone offline memories via your LLM.
4. **Link & Sleep** — Links Hook → DeepRef graph edges (and runs Sleep if enabled).
5. **Audit** — Measures word richness, hollow pointer rate, and operational link safety.
6. **Export** — Saves `<brain_id>.ctxpack` under `Brains/custom/` ready to download or **Install to Locira**.

---

## 5. Recall & Gate Dial-In Presets (Everyday vs Focused Domain)

Our 1,000-evaluation Recall & Gate Dial-In sweep tested 7 operating points (`S0`–`S6`) across In-Brain vs Out-of-Brain questions:

| Preset | Best For | Key Settings | Observed Trade-off |
| :--- | :--- | :--- | :--- |
| **Neural Thalamus (`S0`)** | Everyday general work (default) | `cascade`, `scale=0.86`, `prefilter=0.35`, `t1=0.45`, `t2=0.35`, `top_k=6/3`, `clause=24` | Lowest false alarms (**2.5%–5.0%**), fastest turns |
| **Focused Recall (`S2`)** | Taught domain brains (`M9`/`M10`) | `cascade`, `scale=0.60`, `prefilter=0.15`, `t1=0.35`, `t2=0.30`, `top_k=8/5`, `clause=16` | **2.5× more In-Brain recalls** (`43%–45%` fire rate) on both `M9` and `M10` |

> **Keep Neural Thalamus in `cascade` mode.** In our ablation tests, turning Thalamus off (`mode=off`) crashed accuracy to `12/100` (`p=0.008`), and bypassing Tier 2 (`mode=tier1`) drove false alarms up to `72.5%`.

Switch presets anytime in **Callosa Studio → Settings → Presets** and click **Save & Apply** (or note that clicking a preset card applies it immediately).

---

## 6. Managing Brains & Portable Agent Skill

- **Library:** Open **Brains Library** (Standalone) or **Brain Trainer → Brains Library** (Studio) to download any `.ctxpack` file or click **Install** to import it into live Locira.
- **Mounting:** After installing a brain, open **Callosa Studio → Memory** and toggle it on.
- **Portable Agent Skill:** Other coding agents can follow the exact same best practices via [.agents/skills/locira-brain-builder/SKILL.md](.agents/skills/locira-brain-builder/SKILL.md) and audit any brain with:
  ```bash
  python3 .agents/skills/locira-brain-builder/scripts/audit_brain.py <path-or-brain-id>
  ```

---

## 7. Troubleshooting

| Issue | Fix |
| :--- | :--- |
| **Brain Trainer banner says offline** | Start `./brain_trainer/run.sh` (listens on `http://127.0.0.1:8795`) and click **Retry**. |
| **No LLM models listed** | Start your OpenAI-compatible server (Switchgear, Radiance, vLLM, llama-server, Ollama, LM Studio) or type the URL manually and click **Refresh / Rescan**. |
| **Locira shows offline** | Start `locira ui` (default `:8777`) and click **Rescan**. Callosa stays usable in transparent pass-through mode while offline. |
| **Need to use a different trainer URL** | Set `CALLOSA_TRAINER_URL=http://host:port` before starting Callosa. |
| **Want to inspect logs** | Standalone: open **Runs & Logs**. Studio: toggle **Advanced** to reveal the live console panel under the progress bar. |

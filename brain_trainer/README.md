# Callosa Brain Trainer (Standalone + Studio Integrated)

Build **100% offline, self-contained Locira domain brains** from any topic, local notes, or training-time web research — with a **Simple Mode** for 1-click training and an **Advanced Mode** for power users (Docker + Pi Agent sandbox, custom websearch providers, cognitive architecture tuning, and live agent logs).

For the full walkthrough covering Callosa Studio, tooltips, recall presets (`Neural Thalamus` vs `Focused Recall`), and troubleshooting, see **[../BRAIN_TRAINER.md](../BRAIN_TRAINER.md)**.

## Quick Start (Standalone)

```bash
./brain_trainer/run.sh
```

- **Standalone UI:** http://127.0.0.1:8795/
- **Callosa Studio (integrated tab):** http://127.0.0.1:8790/studio
- **500-Q Benchmark Report (`M0`–`M10`):** http://127.0.0.1:8795/report
- **Recall & Gate Dial-In Report (`S0`–`S6`):** http://127.0.0.1:8795/dialin

## Modes

- **Simple Mode (default):** Pick a topic (or drop `.txt`/`.md` notes), pick an auto-discovered LLM model, choose a preset (`Fast`, `Offline Mastery`, or `Deep Research`), and click **Train Brain**.
- **Advanced Mode:** Toggle **Advanced** to configure:
  - **Sandbox Engine:** `Local Isolated Sandbox` (works immediately, zero Docker required) or `Docker + Pi Agent` (runs `@mariozechner/pi-coding-agent` with `pi-websearch-ext.mjs` and the `locira-brain-builder` skill in an isolated container).
  - **Websearch Provider:** `Auto Free (Wikipedia / EuropePMC / arXiv / DDG)` (no key needed), `SearXNG`, `Brave`, `Tavily`, or `Exa` — strictly used during training-time research. Hollow *"check the docs"* stubs are rewritten into offline facts while real operational links and local IPs are preserved.
  - **Memory Architecture:** Method (`M1`–`M10`, with `M9_scaled_error_driven_facts` recommended default and `M10_web_researched_mastery` for web-researched offline mastery), target memories, temperature, anti-pointer rewriting, Hook → DeepRef `[walk #ID]` links, and optional Locira Sleep consolidation.

## Optional: Build the Docker + Pi Agent Sandbox Image

```bash
docker build -t callosa-brain-trainer:latest brain_trainer/sandbox/
```
(Or click **Build Docker Image** inside Advanced Mode.)

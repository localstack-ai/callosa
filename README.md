<p align="center"><strong>THE FRONTIER OF AI REASONING &amp; MEMORY</strong></p>
<p align="center"><img src="assets/logo.png" alt="Callosa" width="96" /></p>
<h1 align="center">Callosa</h1>
<p align="center">
  Real-time inner-voice proxy for local LLMs — runs 100% on CPU (0 GPU VRAM).<br />
  Companion app for <a href="https://github.com/localstack-ai/locira">Locira</a>.
</p>

## What It Does

- **Mid-thought inner voice:** Watches your local LLM's `<think>` stream and injects relevant saved memories *before* the model commits to a mistake.
- **CPU-only filter (0 GPU VRAM):** Uses a tiny `~18 ms` CPU filter (`174 MB` ONNX) plus an optional `610 MB` CPU sentence distiller — never touches GPU VRAM.
- **Breaks overthinking loops:** Spots when a model is spinning without progress and nudges it to wrap up.
- **Drop-in OpenAI proxy:** Point any agent or app at `http://127.0.0.1:8790/v1` — zero agent code changes.
- **Offline Brain Trainer:** Build self-contained Locira `.ctxpack` domain brains directly inside Callosa Studio (or standalone on `:8795`) with Simple and Advanced modes.

## Screenshots

<p align="center">
  <img src="assets/screenshot-studio-dark.png" alt="Callosa Studio Dark Mode" width="100%" />
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshot-studio-settings.png" alt="Callosa Settings & Presets" width="100%" /><br />
      <sub>Settings &amp; Neural Thalamus Presets</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshot-studio-light.png" alt="Callosa Studio Light Mode" width="100%" /><br />
      <sub>Callosa Studio — Light Mode</sub>
    </td>
  </tr>
</table>

## Test Results

Tested live across `Qwen4-35B-A3B`, `Inkling-2-Mini`, and `Mistral-5-Nano` plus held-out CPU checks ([full report](./BENCHMARK.md)):

| Test | Without Callosa / Keyword Gate | With Callosa v2.1 (CPU-Only) |
| :--- | :--- | :--- |
| **Hidden traps solved** | `0–1 / 8` (bare model) | **`5–6 / 8`** (up to `8 / 8` on Mistral-5) |
| **Wrong-topic false alarms** | Frequent interruptions | **`48%–80%` fewer** live (`0.0%` offline) |
| **Redundant reminders** | Repeats warnings anyway | **`70%–100%` fewer** |
| **Overthinking loops & speed** | Spins or returns empty | **`−79%`** loop text on Mistral-5 · **`18 ms`** CPU (`0` VRAM) |

## Quick Start

```bash
# Install Callosa + CPU memory filter (Linux x86_64)
curl -fsSL https://raw.githubusercontent.com/localstack-ai/callosa/main/install.sh | bash
callosa

# Or from a cloned repo (starts Callosa + Brain Trainer together):
./start.sh                    # foreground
./start.sh -d                 # background
./start.sh --status           # check health
./start.sh --install-service  # enable systemd user autostart on boot
```

Point any OpenAI-compatible client at `http://127.0.0.1:8790/v1` (API key: `callosa`) and open `http://127.0.0.1:8790/studio`.

- **Optional CPU distiller:** append `-s -- --with-tier2` to the install command.
- **From source:** `cargo install --git https://github.com/localstack-ai/callosa.git --tag v2.1.0 --locked`

## Links

- **Live Demo:** [Watch on YouTube](https://youtu.be/dW-OKYWSHBI)
- **Memory Backend:** [Locira](https://github.com/localstack-ai/locira)
- **Releases & Docs:** [v2.1.0 Downloads](https://github.com/localstack-ai/callosa/releases/tag/v2.1.0) · [Brain Trainer & Studio Guide](./BRAIN_TRAINER.md) · [BENCHMARK.md](./BENCHMARK.md) · [Training Pipeline](./thalamus_training/README.md)

## License

> Required Notice: Copyright 2026 Kurt Laughton (https://github.com/localstack-ai/callosa)

Free for noncommercial use under [PolyForm Noncommercial 1.0.0](./LICENSE) (see [NOTICE](./NOTICE)). Commercial licensing: **kurt@apex-outpost.com**.

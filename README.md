<p align="center">
  <img src="assets/logo.png" alt="Callosa Logo" width="112" />
</p>

<h1 align="center">Callosa v2.0</h1>

<p align="center">
  <strong>Clean-room, zero-CLI, auto-discovering Locira companion OpenAI proxy &amp; Callosa Studio.</strong>
</p>

---

## Overview

**Callosa v2.0** is a single-binary Rust proxy that automatically scans `127.0.0.1` and active LAN `/24` subnets for running local LLM servers (vLLM, Radiance, `llama-server`, Ollama, LM Studio, TabbyAPI) and **Locira** (`locira ui`). It exposes an OpenAI-compatible proxy (`0.0.0.0:8790` by default), opens a web GUI (**Classic UI** at `/` and **Callosa Studio** at `/studio`) showing exactly where to point your agent, and injects real-time Locira `<intuition>` flashes and `<brain/>` graph walks into any reasoning LLM stream.

### Key Features
- **Zero-CLI Setup & Control:** Scans your network on launch, auto-selects defaults, opens the GUI, and includes a full **Settings** view (including live port/host rebinding) persisted to `~/.config/callosa/state.json` (automatically migrated from legacy `~/.config/callosa-next/state.json`).
- **Two Synchronized UIs:** Classic dark telemetry UI (`/`) with a one-click **✦ Callosa Studio** switch button, plus the multi-view **Callosa Studio** dashboard (`/studio`).
- **Pure Locira Companion:** Connects to Locira over HTTP (`/v1/brains`, `/v1/recall`, `/v1/viewer/*`, `/v1/telemetry/event`). When Locira is offline, Callosa seamlessly stays up in transparent pass-through mode.
- **Clean-Room Rust Binary:** Single fast native executable with embedded HTML/CSS/JS UIs and zero runtime dependencies.

---

## Quick Start

```bash
cargo run --release
```

Callosa will:
1. Scan `127.0.0.1` and your LAN `/24` subnet(s) for inference servers and Locira.
2. Print the GUI URL and Agent Base URLs (`http://127.0.0.1:8790/v1` and LAN IP) in the terminal.
3. Open the GUI automatically in your browser.

Optional CLI flags (all optional — everything is configurable in the **Settings** tab):

```bash
callosa --host 0.0.0.0 --port 8790 --no-open
```

---

## Repository Layout (Clean Code Review Separation)

All production source code lives strictly in `src/`. All tests and dev/stray artifacts live strictly in `dev/`:

```text
callosa/
├── Cargo.toml              # autotests = false -> wired to dev/tests/*
├── assets/
│   └── logo.png            # App icon & favicon
├── src/                    # PRODUCTION SOURCE CODE ONLY
│   ├── lib.rs
│   ├── main.rs
│   ├── config.rs
│   ├── discovery.rs
│   ├── locira.rs
│   ├── state.rs
│   ├── proxy.rs
│   ├── api.rs
│   ├── cognitive/
│   ├── ui/                 # Classic UI (/)
│   └── ui-studio/          # Callosa Studio (/studio)
└── dev/                    # ALL TESTS & DEV ARTIFACTS
    └── tests/
        ├── adversarial_tests.rs
        ├── cognitive_tests.rs
        ├── discovery_tests.rs
        └── proxy_tests.rs
```

Run the full test suite:

```bash
cargo test
```

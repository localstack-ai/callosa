# Callosa Training Pipeline (`thalamus_training/`)

Isolated 3-track training suite for **Callosa**. Heavy synthesis and training run on Google Colab (G4 96 GB); local scripts run read-only on CPU.

> **Safety:** Do not touch `configs/default.toml`, running benchmarks, `~/.hermes`, `~/.locira`, or `.bench_cache/terminal-bench-2/`. Never commit datasets, weights, or zips.

## The 3 Tracks

| Track | Model | Purpose |
| :--- | :--- | :--- |
| **Track 1** | INT8 ONNX cross-encoder (`174 MB` zip) | Fast `18 ms` CPU filter (homonyms, polarity, loops) |
| **Track 2** | `Qwen3-0.6B` / `1.7B` GGUF | Turns saved notes into 1 short sentence (`SKIP` = 1 token) |
| **Track 3** | Span-masked PEFT LoRA (`labels = -100`) | Teaches LLMs to use whispers & `[walk #ID]` cleanly |

## Files

- `export_seeds.py` — Builds leakage-free `seeds.jsonl.gz` (`10.92 MB`, `17,518` rows) + `split_manifest.json`.
- `01_data_factory_g4.ipynb` — Colab G4 teacher data generator (Tracks 1–3, resumable shards).
- `02_train_tier1_onnx.ipynb` — Trains Track 1 models and exports INT8 ONNX zips.
- `03_train_tier2_gguf.ipynb` — Fine-tunes Track 2 models and exports `Q4_K_M` / `Q8_0` GGUFs.
- `04_train_agent_lora.ipynb` — Trains Track 3 LoRA with `-100` loss masking on injected spans.
- `eval_offline.py` — Local CPU evaluator (Ryzen 9 9950X, 0 VRAM).

## Quick Start

```bash
# 1. Extract seeds (already generated; read-only)
.venv/bin/python thalamus_training/export_seeds.py

# 2. Upload seeds.jsonl.gz to Drive: /MyDrive/callosa_thalamus/seeds.jsonl.gz
# 3. Run notebooks 01 -> 02 / 03 / 04 on Colab G4 (96 GB)

# 4. Evaluate locally on CPU (0 GPU VRAM)
.venv/bin/python thalamus_training/eval_offline.py \
  --tier1-bundle thalamus_training/downloads/tier1_nano_int8.zip \
  --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet
```

## Key Results

| Track | Winner | Key Scores |
| :--- | :--- | :--- |
| **Track 1** (`20,528` rows) | `nli-MiniLM2-L6-H768` INT8 (`174 MB`) | `17.97 ms` p50 CPU · `0.8068` F1 (`tau=0.35`) · `0.0%` homonym FP · `93.8%` polarity skip |
| **Track 2** (`19,465` rows) | `qwen3-0.6b-Q8_0.gguf` (`610 MB`) | `0.7805` OOD F1 · `100%` 1-tok `SKIP` · `0.780` Inkling OOD F1 · `294.6 ms` SKIP p50 |
| **Live 3-Model** | Rust `src/cognitive/thalamus.rs` | `1/8 → 5–6/8` traps · `−48%` to `−80%` homonym FP · `0` boilerplate leaks |

See [../BENCHMARK.md](../BENCHMARK.md) and [TECHNICAL_DOCS.md](./TECHNICAL_DOCS.md) for full details.

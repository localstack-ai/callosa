# 3-Track Pipeline Plan

Isolated plan for building Callosa's Neural Thalamus (Tracks 1 & 2) and Agent LoRA (Track 3) on Colab G4 (`96 GB`), leaving local GPUs untouched.

> **Safety:** Keep work inside `thalamus_training/`. Treat `bench_results/` and `<radiance-configs-dir>` as read-only (`?mode=ro` SQLite). Do not touch `configs/default.toml`, `~/.hermes`, `~/.locira`, or `.bench_cache/terminal-bench-2/`.

## Steps & Compute Budget (`2,000` CUs/month)

| Step | File | Hardware | Est. Time | Est. CUs | Output |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | `export_seeds.py` | Local CPU (RO) | `< 1 min` | `0` | `seeds.jsonl.gz`, `split_manifest.json` |
| 2 | `01_data_factory_g4.ipynb` | Colab G4 (96 GB) | `10–35 min` | `~2–6` | `thalamus_gate_*`, `thalamus_distill_*`, `callosa_agent_lora_*` |
| 3 | `02_train_tier1_onnx.ipynb` | Colab G4 / L4 | `15–20 min` | `~1–4` | `tier1_{nano,small,base}_int8.zip` |
| 4 | `03_train_tier2_gguf.ipynb` | Colab G4 (96 GB) | `20–30 min` | `~4–6` | `{0.6B,1.7B}-{Q4_K_M,Q8_0}.gguf` |
| 5 | `04_train_agent_lora.ipynb` | Colab G4 (96 GB) | `25–60 min` | `~5–11` | `adapter_model.safetensors` |
| 6 | `eval_offline.py` | Local CPU | `< 2 min` | `0` | Latency, RSS, F1 report |

## Strict Anti-Leakage Splits

- **`train`:** 12 TB2 + 5 `django` tasks + `coding-core-v1`, `electronics-diy-v1`, `chemistry-core-v1`, `frontend-ui-v1`, `dfm-3dprint-v1`.
- **`val`:** 4 TB2 tasks + `cad-cadquery-v1`.
- **`ood_test`:** 4 TB2 + 5 `sphinx` tasks + `machining-toolmaker-v1`, `ham-rf-antenna-v1`.
- Any `train`/`val` memory matching an `ood_test` hash or title is dropped (`0` overlap verified).

## Track 3 Local Radiance Targets

| Model | Base HF Checkpoint | Deployment |
| :--- | :--- | :--- |
| `Qwen3.8-27B` | `Qwen/Qwen3.8-27B` | Runtime PEFT `lora_plain` (`o_proj`/`out_proj`/`down_proj`) or merge + `rad-convert` |
| `Qwen4-35B-A3B` | `Qwen/Qwen4-35B-A3B` | Trunk QLoRA → BF16 merge → `rad-convert` |
| `Inkling-2-Mini` | `thinkingmachines/Inkling-2-Mini` | BF16 dequant → LoRA → merge → `rad-convert` |
| Fast test | `Qwen/Qwen3-8B` | Standard HF / GGUF / vLLM |

See [README.md](./README.md) and [TECHNICAL_DOCS.md](./TECHNICAL_DOCS.md) for current results and commands.

# Training Pipeline — Technical Docs

Short engineering reference for `thalamus_training/`. Heavy work runs on Colab G4 (96 GB); local scripts are read-only CPU.

## Flow

`bench_results/* (RO)` → `export_seeds.py` → `seeds.jsonl.gz` (`17,518` rows) → `01_data_factory_g4.ipynb` → Notebooks `02` (ONNX), `03` (GGUF), `04` (LoRA) → `eval_offline.py` (CPU).

## 1. Anti-Leakage Splits (`split_manifest.json`)

| Split | Trace Tasks | Multi-Brain Domains | Seeds (`trace` / `brain` / `graph`) |
| :--- | :--- | :--- | :--- |
| `train` | 12 TB2 + 5 `django` | `coding-core-v1`, `electronics-diy-v1`, `chemistry-core-v1`, `frontend-ui-v1`, `dfm-3dprint-v1` | `4,723` / `5,226` / `1,200` |
| `val` | 4 TB2 | `cad-cadquery-v1` | `1,277` / `600` / `250` |
| `ood_test` | 4 TB2 + 5 `sphinx` | `machining-toolmaker-v1`, `ham-rf-antenna-v1` | `2,792` / `1,200` / `250` |

- `seeds.jsonl.gz`: `10.92 MB`, `task_overlap = 0`, `domain_overlap = 0`, `hash_overlap_train_ood = 0`, `hash_overlap_val_ood = 0`.
- Sources opened read-only (`?mode=ro` SQLite); `2,674` trace files, `85,634` scan events, `8` domain brains.

## 2. Track 1 — Tier 1 ONNX (`02_train_tier1_onnx.ipynb`)

- **Teacher:** `Qwen/Qwen3-32B` BF16 in vLLM (`20,528` rows: `12,953` train / `2,619` val / `4,956` ood_test).
- **Input (`max_len=384`):** `TASK: <goal> | THINK: <clause> [SEP] MEM (<region>): <title> — <content>`.
- **Heads:** 3-class `action_logits` (`0` irrelevant, `1` already compliant, `2` inject) + binary `loop_risk_logit`.
- **Training:** `bf16`, AdamW, cosine LR, focal CE (`gamma=1.5`) + BCE, val temperature scaling, opset-17 INT8 dynamic quant (`MatMul` only, `Gemm` kept FP32).

| Model | Size | Colab p50 | FP32 → INT8 F1 | Homonym FP | Polarity Skip | Parity `< 1%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ms-marco-MiniLM-L6-v2` | `56.1 MB` | `16.6 ms` | `0.5501 → 0.5394` | `83.1%` | `70.8%` | Fail |
| **`nli-MiniLM2-L6-H768`** | `189.9 MB` | `24.0 ms` | **`0.7825 → 0.7736`** | **`0.0%`** | **`91.4%`** | **PASS** |
| `deberta-v3-small` | `445.4 MB` | `49.6 ms` | `0.6928 → 0.6236` | `37.4%` | `89.1%` | Fail |
| `deberta-v3-base` | `514.0 MB` | `102.5 ms` | `0.8311 → 0.6513` | `15.7%` | `82.5%` | Fail |

Local Ryzen 9 9950X (`n = 4,956`, 4 threads): `nli-MiniLM2` hits **`17.97 ms` p50**, `598.7 MB` RSS, `0.00%` homonym FP, `0.639` F1 on `coding-core-v1` (vs `0.211` heuristic).

## 3. Track 2 — Tier 2 GGUF (`03_train_tier2_gguf.ipynb`)

- **Teacher:** `Mistral-5-Nano` MXFP4 via Basalt `v0.10.0` (`19,465` verified rows, `0.0%` empty whispers).
- **Outputs (thinking off):** `SKIP` (1 token), `WRAP_UP: <nudge>`, or `INJECT: <1 first-person sentence>`.
- **Recipe:** `bf16` full fine-tune, `EPOCHS=5`, early stopping, `3×` `WRAP_UP` upsampling, exported via `llama.cpp` (`Q4_K_M` + `Q8_0`).

| Model | `Q4_K_M` / `Q8_0` | OOD Macro F1 | `INJECT` F1 | 1-tok `SKIP` | Boilerplate | Homonym FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3-0.6b`** | `379 MB` / `610 MB` | `0.7841` | `0.704` | `100.0%` | `0.23%` | **`0.00%`** |
| `qwen3-1.7b` | `1.06 GB` / `1.75 GB` | `0.7879` | `0.742` | `100.0%` | `0.46%` | `0.98%` |

Use **`qwen3-0.6b-Q8_0.gguf`** locally with `cache_reuse=0` and first-token `n_probs` calibration (`Q4_K_M` collapses `1.7B` greedy Inkling OOD to `0.000`). See [../BENCHMARK.md](../BENCHMARK.md) for live 3-model scores.

## 4. Track 3 — Agent LoRA (`04_train_agent_lora.ipynb`)

- **Mix:** `40%` clean tool-use + `60%` Callosa turns (`20%` helpful, `15%` noise reject, `15%` positive `[walk #ID]`, `10%` negative no-walk).
- **Loss masking:** Tokenize each segment separately; set `labels = -100` on `system`, `user`, `tool_response`, and `callosa_injected` spans.
- **Targets:** `Qwen3-8B` (fast test), `Qwen3.8-27B` (Radiance `lora_plain` on `o_proj`/`out_proj`/`down_proj` or merge), `Qwen4-35B-A3B` (QLoRA + merge + `rad-convert`). Use `lora_bias="none"`, `use_dora=False`.

## 5. Colab G4 Fixes

- Set `os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"` before importing `vllm`.
- Pass `enforce_eager=True, attention_backend="TRITON_ATTN"` to `LLM(...)` on Blackwell `sm_120`.
- Pin `'transformers==4.49.0' 'huggingface-hub<1.0'` for DeBERTa `spm.model` loading.

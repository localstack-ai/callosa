# Callosa 3-Track Training Pipeline — Technical Documentation (ASD-STE100)

## 1. Purpose
This document describes the three-track training pipeline in `thalamus_training/`. The pipeline builds neural models for Callosa. All data generation and model training run on Google Colab GPUs. No local benchmark GPU performs training work.

> **WARNING:** Do not change running benchmarks, Docker containers, `~/.hermes`, `~/.locira`, or `.bench_cache/terminal-bench-2/`. Treat all files in `bench_results/` and `<radiance-configs-dir>` as read-only.

## 2. Pipeline Tracks
The pipeline has three tracks:
- **Track 1 (Tier 1 Neural Thalamus):** A small CPU cross-encoder in INT8 ONNX format. It detects irrelevant homonyms, compliant thought polarity, and hesitation loops.
- **Track 2 (Tier 2 Neural Thalamus):** A small causal language model (`0.6B` to `1.7B` parameters) in GGUF format. It outputs one `SKIP` token or one natural warning sentence.
- **Track 3 (Callosa-Native Agent LoRA):** A PEFT LoRA adapter for the main agent model. It trains natural whisper use and targeted `[walk #ID]` graph lookups.

## 3. Directory Files
The `thalamus_training/` directory contains these files:
- `README.md`: Run steps and Track 1 result summary.
- `TECHNICAL_DOCS.md`: Standard engineering documentation.
- `TECHNICAL_DOCS_STE100.md`: This ASD-STE100 document.
- `export_seeds.py`: Local read-only script that builds `seeds.jsonl.gz` and `split_manifest.json`.
- `01_data_factory_g4.ipynb`: Colab notebook that runs `Qwen/Qwen3-32B` in vLLM to create all three datasets.
- `02_train_tier1_onnx.ipynb`: Colab notebook that trains Track 1 models and exports INT8 ONNX bundles.
- `03_train_tier2_gguf.ipynb`: Colab notebook that trains Track 2 models and exports GGUF files.
- `04_train_agent_lora.ipynb`: Colab notebook that trains the Track 3 LoRA adapter with masked injection spans.
- `eval_offline.py`: Local CPU test script for Ryzen 9 9950X.

Do not commit `seeds.jsonl.gz`, `.parquet`, `.onnx`, `.gguf`, `.safetensors`, or `.zip` files to Git.

## 4. Seed Extraction Procedure (`export_seeds.py`)
1. Run `.venv/bin/python thalamus_training/export_seeds.py` on the local machine.
2. The script reads all 17 `bench_results/*/run3_callosa_locira/` directories (`2,674` trace files and `85,634` scan events).
3. The script maps `request_id` to `task_id` through `proxy_metrics.jsonl`.
4. The script reads task goals and metadata from parent `results.json` files.
5. The script opens each SQLite memory database in read-only mode (`file:<path>?mode=ro`).
6. The script joins each `(top_brain, top_id)` record to its memory title, content, region, stage, and top three edges.
7. The script keeps all `fired`, `cooldown`, `budget`, `dedup`, and high-ratio `below_tau` (`>= 0.65`) scans.
8. The script adds stratified samples of low-ratio scans and multi-clause reasoning windows.
9. The script samples memories from all 8 domain files in `bench_results/multi_brains/`. It ignores `dry_run_memories.jsonl`.
10. The script drops all `train` and `val` records that match any `ood_test` hash or normalized title.
11. The script writes `seeds.jsonl.gz` (`10.92 MB`, `17,518` records) and `split_manifest.json`.

**Observed seed checks:**
- `unresolved_scan_events`: `0` (all mapped candidate scans resolved cleanly).
- `task_overlap`: `0`.
- `domain_overlap`: `0`.
- `hash_overlap_train_ood`: `0`.
- `hash_overlap_val_ood`: `0`.

## 5. Data Isolation Splits
Each record goes to one fixed split by task ID and domain family:

| Split | Tasks | Multi-Brain Domains | Seed Records (`trace` / `brain` / `graph`) |
|---|---|---|---|
| `train` | 12 Terminal-Bench 2 tasks and 5 `django` SWE-bench tasks | `coding-core-v1`, `electronics-diy-v1`, `chemistry-core-v1`, `frontend-ui-v1`, `dfm-3dprint-v1` | `4,723` / `5,226` / `1,200` |
| `val` | `cancel-async-tasks`, `constraints-scheduling`, `fix-code-vulnerability`, `llm-inference-batching-scheduler` | `cad-cadquery-v1` | `1,277` / `600` / `250` |
| `ood_test` | `configure-git-webserver`, `mcmc-sampling-stan`, `model-extraction-relu-logits`, `sparql-university`, and 5 `sphinx` tasks | `machining-toolmaker-v1`, `ham-rf-antenna-v1` | `2,792` / `1,200` / `250` |

## 6. Data Factory (`01_data_factory_g4.ipynb`)
The notebook runs `Qwen/Qwen3-32B` (`bfloat16`) in vLLM on a Colab G4 GPU (`96 GB` VRAM). On GPUs with less than `70 GB` VRAM, the code switches to `Qwen/Qwen3-32B-AWQ` (`float16`).

**Required Colab G4 Blackwell settings:**
- Set `os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"` before importing `vllm`.
- Pass `enforce_eager=True` to `LLM(...)`.
- Pass `attention_backend="TRITON_ATTN"` to `LLM(...)`.

These settings prevent two Colab errors: Python 3.13 `spawn` crashes and CUDA 13 `flash_attn` PTX errors.

The notebook writes batch shards to `/content/drive/MyDrive/callosa_thalamus/shards_v1/`. If a session stops, the next run resumes from saved shards.

**Track 1 output files (`20,528` total verified rows):**
- `thalamus_gate_train.parquet`: `12,953` rows (`0: 5,000`, `1: 2,013`, `2: 5,940`).
- `thalamus_gate_val.parquet`: `2,619` rows (`0: 801`, `1: 673`, `2: 1,145`).
- `thalamus_gate_ood_test.parquet`: `4,956` rows (`0: 1,942`, `1: 1,263`, `2: 1,751`).

## 7. Track 1 — Tier 1 Neural Thalamus (`02_train_tier1_onnx.ipynb`)
### 7.1 Input Format and Outputs
Maximum input length is `384` tokens:
`TASK: <task goal> | THINK: <recent thought clause> [SEP] MEM (<region>): <title> — <content>`

The dual-head model computes two outputs from attention-masked mean pooling:
1. `action_logits` (3 classes):
   - `0` (`SKIP_IRRELEVANT`): Wrong domain, homonym noise, or unrelated memory item.
   - `1` (`SKIP_COMPLIANT_OR_REDUNDANT`): Relevant topic, but the agent already follows the rule.
   - `2` (`INJECT_NOW`): Relevant trap that the agent does not see yet.
2. `loop_risk_logit` (binary):
   - `0`: The agent makes progress.
   - `1`: The agent repeats checks without progress.

### 7.2 Training and Export Rules
- Pin `'transformers==4.49.0' 'huggingface-hub<1.0'` to prevent DeBERTa tokenizer parse errors.
- Train in `bfloat16` for `4` epochs with AdamW, cosine learning rate, and focal cross-entropy loss (`gamma = 1.5`).
- Fit temperature values and decision thresholds on `val` data only.
- Export ONNX `opset 17` with dynamic `batch` and `seq` dimensions.
- Quantize only `MatMul` operations to INT8 (`per_channel=True`). Keep `Gemm` heads in FP32.
- Test `QInt8` and `QUInt8` on a shuffled `ood_test` slice (`n = 2,000`). Keep the mode with the smaller F1 drop.
- Pack `model.onnx`, tokenizer files, `thalamus_config.json`, and `eval_report.json` into a `.zip` bundle.

### 7.3 Observed Track 1 Results
| Backbone | Model | Quant Mode | INT8 Size | Colab CPU p50 / p95 | FP32 → INT8 Macro F1 | Homonym FP | Polarity Skip | Drop `< 1%` |
|---|---|---|---:|---:|---:|---:|---:|---|
| `nano_en` | `cross-encoder/ms-marco-MiniLM-L6-v2` | `QUInt8_per_channel` | `56.06 MB` | `16.6 / 22.6 ms` | `0.5501 → 0.5394` | `83.1%` | `70.8%` | No |
| `nano` | `cross-encoder/nli-MiniLM2-L6-H768` | `QInt8_per_channel` | `189.94 MB` | `24.0 / 33.5 ms` | `0.7825 → 0.7736` | `0.0%` | `91.4%` | Yes |
| `small` | `microsoft/deberta-v3-small` | `QUInt8_per_channel` | `445.40 MB` | `49.6 / 72.2 ms` | `0.6928 → 0.6236` | `37.4%` | `89.1%` | No |
| `base` | `microsoft/deberta-v3-base` | `QUInt8_per_channel` | `514.00 MB` | `102.5 / 154.2 ms` | `0.8311 → 0.6513` | `15.7%` | `82.5%` | No |

**Key Track 1 results (`n = 2,000` stratified `ood_test` slice):**
- Use `nano` (`cross-encoder/nli-MiniLM2-L6-H768`) for CPU INT8 operation. It is the only model under `1%` F1 loss (`+0.0089`).
- `nano` INT8 achieved `0.7337` inject F1, `0.9176` inject recall, `0.0%` homonym FP, `91.4%` polarity skip, `0.5769` loop F1, and `0.0405` ECE.
- `deberta-v3-base` achieved the highest FP32 macro F1 (`0.8311`). Dynamic INT8 reduced it to `0.6513`. Use FP16 or static QDQ calibration for DeBERTa models.

### 7.4 Local Ryzen 9 9950X CPU Results (`n = 4,956`, 4 Threads, Zero VRAM)
| Model | Size | p50 / p95 / p99 ms | Peak RSS | Macro F1 | Inject P / R / F1 | Homonym FP | Polarity Skip | Loop F1 | `coding-core-v1` F1 | `domain_warm_brain` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Heuristic gate | — | — | — | — | — | — | — | — | `0.211` | `0.226` |
| `tier1_nano_en_int8` | `56.06 MB` | `11.98 / 23.48 / 28.78` | `1437.6 MB` | `0.5491` | `0.452 / 0.936 / 0.610` | `78.21%` | `72.05%` | `0.3310` | `0.580` | `0.502` |
| `tier1_nano_int8` | `189.94 MB` | `17.97 / 32.05 / 38.57` | `598.7 MB` | `0.7755` | `0.608 / 0.910 / 0.729` | `0.00%` | `91.08%` | `0.6618` | `0.639` | `0.631` |

- `tier1_nano_int8` runs in `17.97 ms` median time on 4 CPU threads. It uses zero GPU VRAM.
- `tier1_nano_int8` stops `100%` of homonym test noise (`0.00%` false-positive rate).
- `tier1_nano_int8` skips `91.08%` of compliant minimal-pair thoughts.
- On `coding-core-v1`, `tier1_nano_int8` scores `0.639` F1. The heuristic gate scores `0.211` F1.
- On `domain_warm_brain`, `tier1_nano_int8` scores `0.631` F1. The heuristic gate scores `0.226` F1.
- `tier1_small_int8.zip` and `tier1_base_int8.zip` were not run locally. They failed INT8 parity and need `transformers==4.49.0`.

## 8. Track 2 — Tier 2 Generative Distiller (`03_train_tier2_gguf.ipynb`)
- Train `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` in `bfloat16` without LoRA.
- Disable thinking tokens so non-firing scans emit one `SKIP` token.
- Emit `INJECT: <one first-person sentence>` (max `35` tokens) when `action_label == 2`.
- Emit `WRAP_UP: <one short nudge>` (max `25` tokens) when `loop_risk == 1` and `action_label != 2`.
- Reject outputs that contain `TRIGGER:`, `FAILURE:`, `FIX:`, `VERIFY:`, or `#ID` labels.
- Verify faithfulness with a second teacher pass before training.
- Build `llama.cpp` and export both `Q4_K_M` and `Q8_0` GGUF files.

### 8.1 Observed Track 2 Results (`Mistral-5-Nano` via Basalt on Colab G4)
The Track 2 data factory ran `Mistral-5-Nano-Preview-MXFP4.basalt` on Basalt `v0.10.0` (port `8091`, `32` slots, `100%` VRAM). All three splits produced `0.0%` empty whispers:
- `thalamus_distill_train.parquet`: `12,468` rows (`SKIP: 6,676`, `INJECT: 5,456`, `WRAP_UP: 336`, `91.9%` Pass-2 kept).
- `thalamus_distill_val.parquet`: `2,385` rows (`SKIP: 1,431`, `INJECT: 911`, `WRAP_UP: 43`, `79.6%` Pass-2 kept).
- `thalamus_distill_ood_test.parquet`: `4,612` rows (`SKIP: 3,147`, `INJECT: 1,407`, `WRAP_UP: 58`, `80.4%` Pass-2 kept).

Training used `EPOCHS = 5`, half-epoch greedy validation checks, early stopping (`patience = 3`), and `3x` `WRAP_UP` train upsampling:

| Model | Best Ep | `Q4_K_M` / `Q8_0` | OOD Macro F1 | `INJECT` P / R / F1 | `WRAP_UP` F1 | 1-tok `SKIP` | Boilerplate | Homonym FP | Polarity Skip | `coding-core-v1` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-0.6b` | `1.50` | `379 MB` / `610 MB` | `0.7841` | `0.836 / 0.608 / 0.704` | `0.7619` | `100.0%` | `0.23%` | `0.00%` | `95.28%` | `0.523` |
| `qwen3-1.7b` | `1.00` | `1.06 GB` / `1.75 GB` | `0.7879` | `0.718 / 0.767 / 0.742` | `0.7500` | `100.0%` | `0.46%` | `0.98%` | `87.23%` | `0.620` |

- Both models emit one `SKIP` token on `100.0%` of skip decisions (`p50 = 1.0` output token).
- Local CPU tests on Ryzen 9 9950X show that `Q4_K_M` lowers `INJECT` recall on small models (`1.7B` greedy Inkling OOD `F1 = 0.000`).
- Use `qwen3-0.6b-Q8_0.gguf` (`610 MB`) with `cache_reuse = 0` and first-token `n_probs` calibration (`SKIP`, `IN`, `WR`). At `tau_inject = 0.15`, it gets `0.7805` OOD Macro F1, `0.701` on `coding-core-v1`, `0.684` on `domain_warm_brain`, and `0.780` on Inkling OOD (`0.0%` homonym FP, `294.6 ms` SKIP `p50`).
- Callosa `v2.1.0` runs the Neural Thalamus natively in Rust (`src/cognitive/thalamus.rs` on branch `main`). The Python runtime (`callosa/thalamus.py`, `v2.0.0`) stays on branch `v1`. Default settings are `tier1_tau_inject = 0.45`, `tier2_tau_inject = 0.35`, `loop_min_clause = 5`, `tier2_literal_fallback = true`, and `inner_voice_prompt_mode = "universal_gated"`.
- On live three-model tests (`Qwen4`, `Inkling`, `Mistral-5`), Round 2 cuts homonym false positives by `48%` to `80%`, cuts polarity false positives by `70%` to `100%`, keeps `6/6` distractor resistance, and produces `0` boilerplate echoes. On `Mistral-5`, `W4_universal_gated` gets `4/4` walks, `4/4` solves, and `0/2` false walks.
- `thalamus_training/integration/neural_thalamus.py` is a standalone Python copy on `main`. All `11` unit tests pass.

## 9. Track 3 — Callosa-Native Agent LoRA (`04_train_agent_lora.ipynb`)
- Use `40%` clean tool-use turns with no memory injections.
- Use `60%` Callosa turns: helpful whispers, noise whispers, positive `[walk #ID]` turns, and negative no-walk turns.
- Tokenize each segment separately so BPE tokens never cross an injection boundary.
- Set `labels = -100` for all `system`, `user`, `tool_response`, and `callosa_injected` segments.
- Run the built-in leak test before training step 1.
- Keep `lora_bias = "none"` and `use_dora = False` for Radiance compatibility.
- Supported target profiles:
  - `qwen3-8b` (`Qwen/Qwen3-8B`): fast validation run.
  - `qwen3.8-27b` (`Qwen/Qwen3.8-27B`): runtime PEFT LoRA on `qwen35_fp8` (`o_proj`, `out_proj`, `down_proj`) or full merge.
  - `qwen4-35b-a3b` (`Qwen/Qwen4-35B-A3B`): trunk QLoRA, BF16 merge, and `rad-convert`.

## 10. Local Evaluation Procedure (`eval_offline.py`)
1. Download the `.zip` bundles and `thalamus_gate_ood_test.parquet` to `thalamus_training/downloads/`.
2. Install the CPU runtime packages:
   ```bash
   .venv/bin/pip install onnxruntime tokenizers
   ```
3. Run the Track 1 benchmark on 4 CPU threads:
   ```bash
   .venv/bin/python thalamus_training/eval_offline.py \
     --tier1-bundle thalamus_training/downloads/tier1_nano_int8.zip \
     --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet
   ```
4. Check `p50` latency, `p95` latency, peak RSS RAM, homonym FP rate, and polarity accuracy.
5. Compare results against the heuristic baseline before any change to `callosa/proxy.py`.

## 11. GPU Release Rule
After each Colab run finishes and saves outputs to Google Drive, click **Runtime → Disconnect and delete runtime**. Check **Manage sessions** to confirm that zero active runtimes remain. This stops compute unit billing immediately.

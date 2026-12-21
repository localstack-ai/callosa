# Callosa Neural Thalamus & Agent LoRA Training Pipeline (`thalamus_training/`)

Isolated 3-track training and offline evaluation suite for **Callosa**. Heavy dataset synthesis and training run on Google Colab (**RTX PRO 6000 Blackwell G4 96 GB**, zero load on local GPUs). Local scripts operate strictly read-only against `bench_results/` and `<radiance-configs-dir>`.

> **Safety Boundary:** Do **not** modify `configs/default.toml`, `callosa/`, running benchmark processes, Docker containers, `~/.hermes`, `~/.locira`, or `.bench_cache/terminal-bench-2/` from this directory. Do not commit datasets, weights, or notebooks to `origin/v1`.

---

## Overview of the 3 Tracks

| Track | Artifact | Runtime Target | Solves |
|---|---|---|---|
| **Track 1 — Tier 1 Neural Thalamus** | CPU INT8 ONNX dual-head cross-encoder (`~56–445 MB` INT8) | In-process CPU (`onnxruntime`, 4 threads, zero VRAM) | Homonym / wrong-domain false positives, polarity blindness, hesitation/loop detection |
| **Track 2 — Tier 2 Neural Thalamus** | Tiny generative contextual distiller (`0.6B–1.7B` → `Q4_K_M`/`Q8_0` GGUF) | CPU AVX-512 (1-token `SKIP`, concise first-person `INJECT:` / `WRAP_UP:`) | Distills verbose 320-token memories into 1 natural sentence with zero `TRIGGER:/FIX:/#ID` boilerplate |
| **Track 3 — Callosa-Native Agent LoRA** | Segment-masked PEFT LoRA (`r=16–32`, `alpha=32–64`, `lora_bias="none"`) | Local Radiance (`qwen35_fp8` runtime `lora_plain` or merge + `rad-convert`) | Natural whisper absorption, noise dismissal, targeted voluntary `[walk #ID]`, zero whisper imitation (`labels = -100`) |

---

## Directory Layout

```text
thalamus_training/
├── README.md                    # This file (runbook + quick-start)
├── TECHNICAL_DOCS.md            # Full ML/engineering specification & empirical notes
├── TECHNICAL_DOCS_STE100.md     # Strict ASD-STE100 simplified technical documentation
├── PLAN.md                      # Initial design & build plan
├── export_seeds.py              # Local read-only seed extractor (Python stdlib only)
├── seeds.jsonl.gz               # 10.92 MB, 17,518 leakage-free seeds (do NOT commit)
├── split_manifest.json          # Deterministic split definitions, counts, SHA-256
├── 01_data_factory_g4.ipynb     # Colab G4 96 GB vLLM 32B teacher (Tracks 1, 2, 3)
├── 02_train_tier1_onnx.ipynb    # Track 1 Pareto sweep -> calibrated INT8 ONNX zips
├── 03_train_tier2_gguf.ipynb    # Track 2 BF16 full FT -> Q4_K_M / Q8_0 GGUF export
├── 04_train_agent_lora.ipynb    # Track 3 span-masked (-100) PEFT LoRA + OOD eval
└── eval_offline.py              # Local Ryzen 9 9950X CPU evaluator (ONNX, GGUF, baseline)
```

---

## Quick-Start Runbook

### 1. Extract Leakage-Free Seeds (Local, Read-Only)
Already generated; re-run only if new `bench_results/*/run3_callosa_locira/` runs are added:
```bash
.venv/bin/python thalamus_training/export_seeds.py
```
Outputs `thalamus_training/seeds.jsonl.gz` (`10.92 MB`, `17,518` records) and `thalamus_training/split_manifest.json`. Zero overlap across `task_id`, repository (`django` vs `sphinx`), held-out multi-brain domains, and `ood_test` memory hashes.

### 2. Generate Datasets on Colab G4 (`01_data_factory_g4.ipynb`)
1. Upload `seeds.jsonl.gz` to Google Drive at `/MyDrive/callosa_thalamus/seeds.jsonl.gz`.
2. Open `01_data_factory_g4.ipynb` on a **G4 (96 GB)** runtime (`RUN_TRACKS` defaults to Track 1 only; flip `track2`/`track3` to `True` when ready — shards resume from `shards_v1/`).
3. Verified Colab G4 Blackwell settings (already baked into the notebook):
   - `os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"`
   - `enforce_eager=True`
   - `attention_backend="TRITON_ATTN"`
   - Auto-VRAM fallback to `Qwen/Qwen3-32B-AWQ` (`float16`, `max_model_len=4096`) if Colab assigns a 40 GB GPU.

### 3. Train & Export Models
- **Track 1 (`02_train_tier1_onnx.ipynb`):** Uses pinned `'transformers==4.49.0' 'huggingface-hub<1.0'` to avoid the `transformers` 5.x DeBERTa `spm.model`/`tiktoken` bug. Exports zipped INT8 ONNX bundles to `Drive/bundles/tier1_<name>_int8.zip` plus `tier1_pareto_summary.csv`.
- **Track 2 (`03_train_tier2_gguf.ipynb`):** Full-finetunes `Qwen/Qwen3-0.6B` + `1.7B` (toggleable to `Qwen2.5-0.5B/1.5B-Instruct`) with thinking disabled so `SKIP` emits in 1 token; exports `Q4_K_M` and `Q8_0` GGUFs via `llama.cpp`.
- **Track 3 (`04_train_agent_lora.ipynb`):** Select `TARGET_PROFILE` (`qwen3-8b`, `qwen3.8-27b`, or `qwen4-35b-a3b`). Enforces `labels = -100` on every `callosa_injected` span via `CallosaSpanMaskedCollator` with a mandatory pre-training leak self-test.

### 4. Local Offline Evaluation (Ryzen 9 9950X CPU, Zero VRAM)
```bash
# Baseline heuristic stats (no extra dependencies)
.venv/bin/python thalamus_training/eval_offline.py \
  --baseline-only --seeds thalamus_training/seeds.jsonl.gz

# Track 1 INT8 ONNX bundle benchmark (4 CPU threads, zero GPU VRAM)
.venv/bin/pip install onnxruntime tokenizers
.venv/bin/python thalamus_training/eval_offline.py \
  --tier1-bundle thalamus_training/downloads/tier1_nano_int8.zip \
  --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet

# Track 2 GGUF benchmark (CPU-only)
.venv/bin/python thalamus_training/eval_offline.py \
  --tier2-gguf thalamus_training/downloads/qwen3-0.6b-Q4_K_M.gguf \
  --distill-parquet thalamus_training/downloads/thalamus_distill_ood_test.parquet
```
Do **not** wire into live `callosa/proxy.py` until local Ryzen 9 9950X offline metrics are reviewed.

---

## Track 1 Live Results (Colab G4 96 GB, `Qwen/Qwen3-32B` BF16 Teacher)

### Dataset (`20,528` Teacher-Verified Rows, `21 MB` Total)
| Split | File | Size | Rows | `action_label` (`0` / `1` / `2`) |
|---|---|---:|---:|---|
| `train` | `thalamus_gate_train.parquet` | `14.0 MB` | `12,953` | `5,000` / `2,013` / `5,940` |
| `val` | `thalamus_gate_val.parquet` | `2.2 MB` | `2,619` | `801` / `673` / `1,145` |
| `ood_test` | `thalamus_gate_ood_test.parquet` | `4.3 MB` | `4,956` | `1,942` / `1,263` / `1,751` |

`train` composition: `real_trace` (`4,723`), `domain_synth` (`4,169`), `polarity_minimal_pair` (`1,931`), `loop_hard` (`1,073`), `homonym_hard_neg` (`1,057`). `loop_risk`: `0` (`12,554`), `1` (`399`).

### 4-Backbone Pareto Ladder (Stratified `ood_test` Parity Slice, `n = 2,000`)
| Backbone | HF Model ID | Quant Mode | INT8 Size (zip) | Colab CPU p50 / p95 | FP32 → INT8 Macro F1 (drop) | Inject F1 | Homonym FP | Polarity Skip Acc | Loop F1 | Parity `< 1%` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nano_en` | `cross-encoder/ms-marco-MiniLM-L6-v2` | `QUInt8_per_channel` | `56.06 MB` (`52 MB`) | `16.6 / 22.6 ms` | `0.5501 → 0.5394` (`+0.0107`) | `0.6131` | `83.1%` | `70.8%` | `0.3214` | Fail |
| **`nano`** | **`cross-encoder/nli-MiniLM2-L6-H768`** | **`QInt8_per_channel`** | **`189.94 MB` (`174 MB`)** | **`24.0 / 33.5 ms`** | **`0.7825 → 0.7736` (`+0.0089`)** | **`0.7337`** | **`0.0%`** | **`91.4%`** | **`0.5769`** | **PASS** |
| `small` | `microsoft/deberta-v3-small` | `QUInt8_per_channel` | `445.40 MB` (`328 MB`) | `49.6 / 72.2 ms` | `0.6928 → 0.6236` (`+0.0692`) | `0.6648` | `37.4%` | `89.1%` | `0.5926` | Fail |
| `base` | `microsoft/deberta-v3-base` | `QUInt8_per_channel` | `514.00 MB` (`388 MB`) | `102.5 / 154.2 ms` | `0.8311 → 0.6513` (`+0.1798`) | `0.6758` | `15.7%` | `82.5%` | `0.5172` | Fail |

**Winner for CPU INT8 deployment:** **`nano` (`cross-encoder/nli-MiniLM2-L6-H768`)** — `0.7736` INT8 macro F1 (`+0.0089` drop, `< 1%` PASS), **`0.0%` homonym FP**, **`91.4%` polarity skip**, `ece = 0.0405`, `24.0 ms` p50 on Colab Xeon. *(Note: `deberta-v3-base` hit the highest **FP32** ceiling of **`0.8311`**, so use static QDQ or FP16/BF16 ONNX rather than dynamic INT8 if exploring DeBERTa further.)*

*(Note: Colab CPU latency uses Xeon cores; see the local Ryzen 9 9950X AVX-512 results below.)*

### Local Ryzen 9 9950X CPU Benchmark (`4` Threads, Zero GPU VRAM, Full `ood_test` `n = 4,956`)
| Model | INT8 Size | p50 / p95 / p99 ms | Peak RSS | Macro F1 | Inject P / R / F1 | Homonym FP | Polarity Skip | Loop F1 | `coding-core-v1` F1 | `domain_warm_brain` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Heuristic `MetacognitiveGate` | — | — | — | — | — | — | — | — | `0.211` (`P=0.551, R=0.131`) | `0.226` (`P=0.708, R=0.134`) |
| `tier1_nano_en_int8` (`ms-marco-MiniLM-L6-v2`) | `56.06 MB` | `11.98 / 23.48 / 28.78 ms` | `1437.6 MB` | `0.5491` | `0.452 / 0.936 / 0.610` | `78.21%` | `72.05%` | `0.3310` | `0.580` (`P=0.418, R=0.946`) | `0.502` (`P=0.353, R=0.868`) |
| **`tier1_nano_int8` (`nli-MiniLM2-L6-H768`)** | **`189.94 MB`** | **`17.97 / 32.05 / 38.57 ms`** | **`598.7 MB`** | **`0.7755`** | **`0.608 / 0.910 / 0.729`** | **`0.00%`** | **`91.08%`** | **`0.6618`** | **`0.639` (`P=0.506, R=0.865`)** | **`0.631` (`P=0.495, R=0.868`)** |

- `tier1_nano_int8` hits **`17.97 ms` p50** (well under the `25 ms` CPU budget), **`0.00%` homonym FP**, **`91.08%` polarity skip**, and **`3.0×` higher F1 on `coding-core-v1`** (`0.639` vs. `0.211`) and **`2.8×` higher F1 on `domain_warm_brain`** (`0.631` vs. `0.226`) vs. the heuristic gate.
- `tier1_small_int8.zip` and `tier1_base_int8.zip` are stored in `downloads/` for reference; they use DeBERTa `spm.model` and failed dynamic INT8 parity on Colab, so they were skipped locally to avoid installing conflicting `transformers==4.49.0` into `.venv`.
- Raw JSON reports: `thalamus_training/downloads/{eval_heuristic_ood,eval_nano_ryzen,eval_nano_en_ryzen,tau_sweep_nano}.json`.

### `tau_inject` Operating-Point Sweep (`tier1_nano_int8`, Full `ood_test` `n = 4,956`)
| `tau_inject` | OOD Macro F1 | Inject P / R / F1 | Homonym FP | Polarity Skip | `coding-core-v1` F1 | `domain_warm_brain` F1 |
|---:|---:|---:|---:|---:|---:|---:|
| `0.25` | `0.7755` | `0.608 / 0.910 / 0.729` | `0.0%` | `91.1%` | `0.639` | `0.631` |
| **`0.35` *(default)*** | **`0.8068`** | **`0.680 / 0.799 / 0.735`** | **`0.0%`** | **`93.8%`** | **`0.633`** | **`0.615`** |
| `0.45` *(strict)* | `0.8006` | `0.760 / 0.646 / 0.699` | `0.0%` | `95.8%` | `0.549` | `0.524` |
| `0.50` | `0.7929` | `0.813 / 0.578 / 0.676` | `0.0%` | `96.7%` | `0.495` | `0.458` |

---

## Track 2 Live Results (Colab G4 96 GB, `Basalt v0.10.0` + `Mistral-5-Nano` MXFP4 Teacher)

### Dataset (`19,465` Teacher-Verified Rows, `0.0%` Empty Whispers, `19.8 MB` Total)
| Split | File | Size | Rows | `SKIP` / `INJECT` / `WRAP_UP` | Pass-2 Judge Kept |
|---|---|---:|---:|---|---:|
| `train` | `thalamus_distill_train.parquet` | `14.0 MB` | `12,468` | `6,676` / `5,456` / `336` | `91.9%` (`5,456 / 5,940`) |
| `val` | `thalamus_distill_val.parquet` | `1.9 MB` | `2,385` | `1,431` / `911` / `43` | `79.6%` (`911 / 1,145`) |
| `ood_test` | `thalamus_distill_ood_test.parquet` | `3.9 MB` | `4,612` | `3,147` / `1,407` / `58` | `80.4%` (`1,407 / 1,751`) |

### SOTA BF16 Full Fine-Tune Results (`ood_test` Stratified Slice, `n = 2,000`)
Trained with `EPOCHS = 5`, half-epoch `val_loss` + greedy `val_decision_macro_f1` checkpointing, early stopping (`patience = 3` half-epochs), `3×` `WRAP_UP` train upsampling, `weight_decay = 0.05`, effective batch size `32`, `8%` warmup cosine decay to `0.1×` peak LR:

| Model | Best Ep | `Q4_K_M` / `Q8_0` | Val Macro F1 | OOD Macro F1 | `SKIP` F1 | `INJECT` P / R / F1 | `WRAP_UP` P / R / F1 | 1-tok `SKIP` | Boilerplate | Homonym FP | Polarity Skip | `coding-core-v1` F1 | `domain_warm_brain` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`qwen3-0.6b`** | `1.50` | `379 MB` / `610 MB` | `0.8640` | `0.7841` | **`0.8863`** | **`0.836` / `0.608` / `0.704`** | **`0.941` / `0.640` / `0.762`** | **`100.0%`** | **`0.23%`** | **`0.00%`** | **`95.28%`** | `0.523` | `0.443` |
| **`qwen3-1.7b`** | `1.00` | `1.06 GB` / `1.75 GB` | **`0.8706`** | **`0.7879`** | `0.8719` | `0.718` / **`0.767`** / **`0.742`** | `0.783` / **`0.720`** / `0.750` | **`100.0%`** | **`0.46%`** | `0.98%` | `87.23%` | **`0.620`** | **`0.608`** |

- **`qwen3-0.6b-Q4_K_M` (`379 MB`)** is the sharpest **precision filter** behind Tier 1 in a cascade (`83.6%` INJECT P, `0.00%` homonym FP, `95.28%` polarity skip, `0.23%` boilerplate, `p50 = 1.0` output token).
- **`qwen3-1.7b-Q4_K_M` (`1.06 GB`)** achieves the highest **standalone F1** (`0.7879` macro, `0.742` INJECT F1, **`0.620` on `coding-core-v1`** vs. `0.178` heuristic = **`3.47×`**).
- Both models + `tier2_summary.csv` + `*_eval_report.json` + `*_ood_preds.jsonl` are saved in Google Drive `/MyDrive/callosa_thalamus/ggufs/`.

### Integration Status (`Callosa v2.0.0`)
The Neural Thalamus coordinator is integrated natively in **Rust** ([`src/cognitive/thalamus.rs`](../src/cognitive/thalamus.rs) on branch `main`, Callosa `v2.1.0`) and in **Python** (`callosa/thalamus.py` on branch `v1`, Callosa `v2.0.0`). See [`../BENCHMARK.md`](../BENCHMARK.md) for the complete local Track 2 `Q8_0` + 3-model Round 1 → Round 2/3 results. On `main`, `thalamus_training/integration/neural_thalamus.py` is kept as a standalone Python reference copy synced with `v1:callosa/thalamus.py`.

### Key Local Track 2 & Live 3-Model Highlights
- **`qwen3-0.6b-Q8_0.gguf` (`610 MB`, `tau_inject=0.15`, `cache_reuse=0`)** won locally over `1.7B`: `0.7805` OOD Macro F1, `coding-core-v1` **`0.701`** (`3.3×` heuristic), `domain_warm_brain` **`0.684`** (`3.0×`), Inkling OOD **`0.780`** (`2.0×`, `0.0%` homonym FP, `294.6 ms` SKIP p50). `Q4_K_M` collapsed `1.7B` greedy Inkling OOD to `0.000` F1.
- **Live 3-Model Round 2/3 (`T1=0.45, T2=0.35, loop_min_clause=5, W4 universal_gated`):** S1 Causal `1/8 → 6/8` on Qwen4 (`4_hybrid_universal` & `2_conv_iv`) and Inkling (`2_conv_iv`), `1/8 → 5/8` on Mistral-5 (R2; `4/8` R3 with `0` early hijacks); S2 `4/4` walk & solve, `0/2` false walks on Mistral-5; Homonym FP **`−48%` to `−80%`**; Polarity FP **`−70%` to `−100%`**; **`6/6`** distractor resistance; **`0`** boilerplate echoes.
- Interactive HTML report: `thalamus_training/reports/neural_thalamus_benchmark_report.html`.

---

## Key Rules for Later Repo Integration
- Keep `.gitignore` excluding `seeds.jsonl.gz`, `*.parquet`, `*.onnx`, `*.gguf`, `*.safetensors`, `*.zip`, `release_assets/`, and local `downloads/`.
- Commit only clean source scripts (`export_seeds.py`, `eval_offline.py`), notebooks (outputs cleared), manifests, and docs (`README.md`, `TECHNICAL_DOCS.md`, `TECHNICAL_DOCS_STE100.md`).

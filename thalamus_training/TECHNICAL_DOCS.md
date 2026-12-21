# Callosa 3-Track Training Pipeline — Technical Documentation

## 1. System Architecture

The training pipeline decouples **offline dataset synthesis** (Colab G4 96 GB running a 32B teacher in vLLM), **model training & quantized export** (Tracks 1, 2, and 3), and **CPU-only offline evaluation** (`eval_offline.py` on Ryzen 9 9950X). No local Switchgear GPUs are used during synthesis or training, and no live Callosa proxy code is modified until offline benchmarks are approved.

```mermaid
flowchart LR
    B["bench_results/* (read-only)\nrun3 traces + ?mode=ro SQLite\n8 distilled multi-brains"] --> S["export_seeds.py\n(local stdlib, RO)"]
    S -->|"seeds.jsonl.gz (10.92 MB)\nsplit_manifest.json"| D["01_data_factory_g4.ipynb\nColab G4 96 GB\nQwen3-32B BF16 (vLLM)"]
    D -->|"thalamus_gate_*.parquet\n(20,528 verified rows)"| T1["02_train_tier1_onnx.ipynb\nDual-Head Cross-Encoder\nINT8 ONNX Export"]
    D -->|"thalamus_distill_*.parquet"| T2["03_train_tier2_gguf.ipynb\n0.6B / 1.7B BF16 Full FT\nllama.cpp Q4_K_M / Q8_0"]
    D -->|"callosa_agent_lora_*.jsonl"| T3["04_train_agent_lora.ipynb\nSpan-Masked (-100) PEFT LoRA\nRadiance-Compatible"]
    T1 --> E["eval_offline.py\nLocal Ryzen 9 9950X CPU\n(4 threads, 0 VRAM)"]
    T2 --> E
```

---

## 2. Read-Only Seed Extraction (`export_seeds.py`)

### 2.1 Data Sources & Join Keys
All source artifacts under `bench_results/` are opened read-only; SQLite memory databases are opened strictly via URI mode `file:<abs_path>?mode=ro`:

1. **Trace scans (`record_type = "trace_scan"`):**
   - Scanned all **17** `bench_results/*/run3_callosa_locira/` runs (**2,674** trace JSONL files, **85,634** `subconscious_scan` events).
   - Joined `request_id → task_id` via each run's `proxy_metrics.jsonl` and resolved short task goal / category / suite / warm brain from parent `results.json` (never reads `.bench_cache/terminal-bench-2/`).
   - Joined `(top_brain, top_id) → (title, content, content_hash, brain_region, trust_score, stage)` against `locira_home/permanent/brain.db` and `project/.locira/memory.db` (fallback: `bench_results/tb2_20_domain_study/domain_warm_brain/permanent/brain.db`), attaching up to 3 top outgoing edges per item.
   - **Resolution rate:** `63,185 / 67,694` candidate scans (`93.34%`) resolved; `unresolved_scan_events = 0` (`100%` SQLite resolution for every scan whose request completed and logged in `proxy_metrics.jsonl`; `4,509` in-flight scans had no `proxy_metrics.jsonl` entry).
   - **Stratification:** Kept 100% of `fired`, `cooldown`, `budget`, `dedup`, and borderline `below_tau` (`top_ratio >= 0.65`), plus deterministic subsamples of low-ratio `below_tau` and `clause_index >= 8` long-reasoning windows (sliding window of 3 prior clauses attached).
   - **Deduplication:** `(split, task_id, normalized_clause[:160], memory_content_hash)`.
2. **Multi-brain memory pools (`record_type = "brain_memory"`):**
   - Sampled from `{domain}/{domain}_memories.jsonl` (explicitly excluding `dry_run_memories.jsonl`) across all 8 domains under `bench_results/multi_brains/`: `coding-core-v1` (`1,200`), `electronics-diy-v1` (`1,200`), `chemistry-core-v1` (`1,200`), `frontend-ui-v1` (`1,200`), `dfm-3dprint-v1` (`490`), `cad-cadquery-v1` (`600`), `machining-toolmaker-v1` (`600`), `ham-rf-antenna-v1` (`600`).
3. **Graph-linked pairs (`record_type = "graph_pair"`):**
   - Extracted `(root_memory, rel, neighbor_memory)` tuples from `domain_warm_brain/permanent/brain.db` prioritizing causal/fix edges (`fixes`, `fixed_by`, `caused_by`, `supports`, `prevents`, `supersedes`, `depends_on`). Any edge spanning two distinct splits is dropped.

### 2.2 Anti-Leakage Split Boundaries & Assertions

Every seed is assigned deterministically by **both `task_id` / repo AND domain family** before leaving the workstation:

| Split | Trace Tasks (`task_id`) | Multi-Brain Domains | Seed Counts (`trace_scan` / `brain_memory` / `graph_pair`) |
|---|---|---|---|
| `train` | 12 TB2 tasks (`bn-fit-modify`, `build-cython-ext`, `chess-best-move`, `dna-assembly`, `extract-moves-from-video`, `feal-differential-cryptanalysis`, `feal-linear-cryptanalysis`, `log-summary-date-ranges`, `portfolio-optimization`, `protein-assembly`, `train-fasttext`, `video-processing`) + 5 SWE-bench `django` tasks | `coding-core-v1`, `electronics-diy-v1`, `chemistry-core-v1`, `frontend-ui-v1`, `dfm-3dprint-v1` | `4,723` / `5,226` / `1,200` |
| `val` | 4 TB2 tasks (`cancel-async-tasks`, `constraints-scheduling`, `fix-code-vulnerability`, `llm-inference-batching-scheduler`) | `cad-cadquery-v1` | `1,277` / `600` / `250` |
| `ood_test` | 4 TB2 tasks (`configure-git-webserver`, `mcmc-sampling-stan`, `model-extraction-relu-logits`, `sparql-university`) + 5 SWE-bench `sphinx` tasks | `machining-toolmaker-v1`, `ham-rf-antenna-v1` | `2,792` / `1,200` / `250` |

**Verified leakage checks (`split_manifest.json`):**
- `seeds.jsonl.gz` size: **`10.92 MB`** (`17,518` total records), SHA-256: `3a9cb28c46441acb0a51be6538f9c13f6e27c1255570c8963aeee31d3dc4bc7f`.
- `ood_protected_hashes`: `2,165` | `ood_protected_titles`: `2,154`
- Dropped from `train`/`val` due to overlap with `ood_test`: `3,041` trace scans, `64` brain memories.
- Final verified overlaps: `task_overlap = 0`, `domain_overlap = 0`, `hash_overlap_train_ood = 0`, `hash_overlap_val_ood = 0`.
- `ood_test` `source_brain` breakdown: `domain_warm_brain` (`1,433`), `coding-core-v1` (`1,190`), `permanent` (`91`), `project` (`78`).

---

## 3. Data Factory (`01_data_factory_g4.ipynb`)

- **Teacher:** `Qwen/Qwen3-32B` in `bfloat16` (~61.03 GiB weights, ~20–27 GiB KV cache, `88,071 MiB / 97,887 MiB` total VRAM) running offline batched inference in vLLM on **Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`)** with `enable_thinking=False` for Track 1/2 classification and structured JSON output schemas (`Literal[0, 1, 2]` / `Literal[0, 1]`, no `ge`/`le`/`max_length` constraints for broad `xgrammar` compatibility, wrapped in `safe_json()`).
- **Auto-VRAM fallback:** When `< 70 GB` VRAM is detected (e.g., A100-40GB), automatically selects `Qwen/Qwen3-32B-AWQ` (`dtype="float16"`, `max_model_len=4096`, `BATCH_SIZE=256`).
- **Shard checkpointing:** Every 512-item batch appends and flushes to `/content/drive/MyDrive/callosa_thalamus/shards_v1/<job>.jsonl`, enabling zero-loss resumption.
- **Observed Track 1 teacher throughput:** `~563–630 items/min` (`2,276` input tok/s, `427` output tok/s peak).
- **Generated Track 1 Datasets (`20,528` deduplicated rows, `21 MB` total):**
  - `thalamus_gate_train.parquet`: `12,953` rows (`action_label`: `{0: 5000, 1: 2013, 2: 5940}`, `loop_risk`: `{0: 12554, 1: 399}`, `example_type`: `real_trace=4723`, `domain_synth=4169`, `polarity_minimal_pair=1931`, `loop_hard=1073`, `homonym_hard_neg=1057`).
  - `thalamus_gate_val.parquet`: `2,619` rows (`action_label`: `{0: 801, 1: 673, 2: 1145}`).
  - `thalamus_gate_ood_test.parquet`: `4,956` rows (`action_label`: `{0: 1942, 1: 1263, 2: 1751}`).
- **Note on `loop_hard` yield:** `t1_loop_train.jsonl` generated `3,500` items, of which `1,073` survived length + `input_text` dedup filtering (and teacher `loop_risk=1` occurred in `399` train rows). Future iterations can raise loop-risk diversity by sampling varied task goals per loop prompt.

---

## 4. Track 1 — Tier 1 Neural Thalamus (`02_train_tier1_onnx.ipynb`)

### 4.1 Model & Loss Design
- **Input serialization (`max_length = 384`):**
  `TASK: <short task goal> | THINK: <recent reasoning clause> [SEP] MEM (<region>): <title> — <content>`
- **Architecture (`NeuralThalamusDualHead`):** Hugging Face encoder (`AutoModel`) → attention-masked mean pooling → `Dropout(0.15)` → two linear heads:
  - `action_head`: `[H → 3]` (`0 = SKIP_IRRELEVANT`, `1 = SKIP_COMPLIANT_OR_REDUNDANT`, `2 = INJECT_NOW`)
  - `loop_head`: `[H → 1]` (`1` = analysis-paralysis loop, `0` = productive progress)
- **Optimization:** `bf16` autocast, AdamW (`weight_decay = 0.01`), cosine LR schedule (`6%` warmup), `4` epochs, gradient clip `1.0`, best `val_macro_f1` checkpointing.
- **Loss:**
  $$\mathcal{L} = \mathcal{L}_{\text{focal-CE}}(z_a, y_a; w_c, \gamma=1.5) + 0.35 \cdot \mathcal{L}_{\text{BCE}}(z_l, y_l; w_{\text{pos}})$$
  where $w_c$ is normalized inverse-sqrt class frequency and $w_{\text{pos}} = \min(8.0, \max(1.0, N_{\text{neg}}/N_{\text{pos}}))$.
- **Calibration (fit strictly on `val`):** LBFGS post-hoc temperature scaling (`action_temperature`, `loop_temperature`) plus 23-point threshold sweep (`tau_inject`, `tau_loop` ∈ `[0.25, 0.80]`).

### 4.2 ONNX Export & Quantization Strategy
- Exports opset-17 ONNX (`dynamo=False`) with dynamic axes (`batch`, `seq`) and inputs `input_ids`, `attention_mask` → outputs `action_logits`, `loop_risk_logit`.
- Applies **dynamic per-channel INT8 quantization restricted to `op_types_to_quantize=["MatMul"]`**, keeping the tiny 3-output / 1-output `Gemm` classifier heads and embedding `Gather` ops in FP32 to protect logit calibration.
- Runs a stratified, shuffled `ood_test` parity slice (`n = 2,000`, seeded) comparing `QInt8_per_channel` vs. `QUInt8_per_channel` and selecting whichever has the smaller `|Δ macro F1|` against FP32 (target `< 0.01`).
- Packages `model.onnx`, `thalamus_config.json`, `eval_report.json`, and tokenizer files into `tier1_<name>_int8.zip`.

### 4.3 Empirical Findings (Track 1)
| Backbone | Model | Quant Mode | INT8 Size (zip) | Colab CPU p50 / p95 | OOD FP32 → INT8 Macro F1 (drop) | Inject F1 | Homonym FP | Polarity Skip Acc | Loop F1 | ECE | Parity `< 1%` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nano_en` | `cross-encoder/ms-marco-MiniLM-L6-v2` | `QUInt8_per_channel` | `56.06 MB` (`52 MB`) | `16.6 / 22.6 ms` | `0.5501 → 0.5394` (`+0.0107`) | `0.6131` | `83.1%` | `70.8%` | `0.3214` | `0.0292` | Fail |
| **`nano`** | **`cross-encoder/nli-MiniLM2-L6-H768`** | **`QInt8_per_channel`** | **`189.94 MB` (`174 MB`)** | **`24.0 / 33.5 ms`** | **`0.7825 → 0.7736` (`+0.0089`)** | **`0.7337`** | **`0.0%`** | **`91.4%`** | **`0.5769`** | **`0.0405`** | **PASS** |
| `small` | `microsoft/deberta-v3-small` | `QUInt8_per_channel` | `445.40 MB` (`328 MB`) | `49.6 / 72.2 ms` | `0.6928 → 0.6236` (`+0.0692`) | `0.6648` | `37.4%` | `89.1%` | `0.5926` | `0.1105` | Fail |
| `base` | `microsoft/deberta-v3-base` | `QUInt8_per_channel` | `514.00 MB` (`388 MB`) | `102.5 / 154.2 ms` | `0.8311 → 0.6513` (`+0.1798`) | `0.6758` | `15.7%` | `82.5%` | `0.5172` | `0.0590` | Fail |

Key takeaways:
1. **NLI pretraining is decisive:** `nli-MiniLM2-L6-H768` outperformed `ms-marco-MiniLM-L6-v2` by **`+23.4` macro F1 points** on the exact same stratified `ood_test` slice (`0.7736` vs. `0.5394`), driving homonym FP from `83.1%` down to **`0.0%`** and raising polarity skip accuracy to **`91.4%`**.
2. **Quantization robustness favors MiniLM2 over DeBERTa-v3:** `nli-MiniLM2` achieved **`< 1%` INT8 drop (`+0.0089`)** and `24.0 ms` p50 on Colab Xeon (faster on Ryzen 9 9950X AVX-512). Both DeBERTa-v3 models degraded severely under dynamic INT8 (`small`: `+6.92%`, `base`: `+17.98%`) due to disentangled relative-position attention sensitivity — even though **`deberta-v3-base` achieved the highest FP32 ceiling (`0.8311`)**. Use static QDQ calibration or FP16/BF16 ONNX (not dynamic INT8) if deploying DeBERTa-v3.
3. **Why `nano` is `189.94 MB`:** Its 250k-token multilingual XLM-RoBERTa embedding table remains FP32 (`Gather` preserved). Pruning unused non-English vocab rows would shrink it significantly without changing active English accuracy.

### 4.4 Local Ryzen 9 9950X CPU Benchmark (`eval_offline.py`, 4 Threads, Zero VRAM)
Evaluated on the full held-out `thalamus_gate_ood_test.parquet` (`n = 4,956`, `onnxruntime 1.32.0`, `tokenizers 1.0.0` `CompiledTokenizer` API):

| Model | INT8 Size | p50 / p95 / p99 ms | Peak RSS | Macro F1 | Inject P / R / F1 | Homonym FP | Polarity Skip (exact cls1) | Loop F1 | `coding-core-v1` F1 | `domain_warm_brain` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Heuristic `MetacognitiveGate` | — | — | — | — | — | — | — | — | `0.211` (`P=0.551, R=0.131`) | `0.226` (`P=0.708, R=0.134`) |
| `tier1_nano_en_int8` (`ms-marco-MiniLM-L6-v2`) | `56.06 MB` | `11.98 / 23.48 / 28.78 ms` | `1437.64 MB` | `0.5491` | `0.4524 / 0.9360 / 0.6100` | `78.21%` | `72.05%` (`70.45%`) | `0.3310` | `0.580` (`P=0.418, R=0.946`) | `0.502` (`P=0.353, R=0.868`) |
| **`tier1_nano_int8` (`nli-MiniLM2-L6-H768`)** | **`189.94 MB`** | **`17.97 / 32.05 / 38.57 ms`** | **`598.65 MB`** | **`0.7755`** | **`0.6075 / 0.9103 / 0.7287`** | **`0.00%`** | **`91.08%` (`90.82%`)** | **`0.6618`** | **`0.639` (`P=0.506, R=0.865`)** | **`0.631` (`P=0.495, R=0.868`)** |

- Note on `slice` F1: `coding-core-v1` (`n = 1,673`) and `domain_warm_brain` (`n = 1,916`) heuristic metrics are scored over the labeled `real_trace` scans carrying `heuristic_decision`; Tier 1 is scored over the full slice (`real_trace` + synthetic contrast rows).
- `tier1_small_int8.zip` and `tier1_base_int8.zip` require DeBERTa `spm.model` (`transformers==4.49.0`) and failed dynamic INT8 parity (`+6.92%`, `+17.98%`); they were not evaluated in `.venv` to preserve `tokenizers 1.0.0`.
- `eval_offline.py` was updated to support both `tokenizers < 1.0` (`enable_truncation`) and `tokenizers >= 1.0` (`Truncation` + `compile()`).

---

## 5. Track 2 — Tier 2 Generative Distiller (`03_train_tier2_gguf.ipynb`)

- **Goal:** Replace verbose structured memories (`TRIGGER:/FAILURE:/FIX:/VERIFY:`) with a 1-sentence, first-person contextual inner-voice whisper grounded in `THINK`, while returning a **1-token `SKIP`** on non-firing scans.
- **Grammar (thinking disabled):**
  - `SKIP` (when `action_label in {0, 1}` and `loop_risk == 0`)
  - `WRAP_UP: <1 concise nudge, <= 25 tokens>` (when `loop_risk == 1` and `action_label != 2`)
  - `INJECT: <1 conversational first-person sentence, <= 35 tokens, zero TRIGGER:/FIX:/#ID boilerplate>` (when `action_label == 2`)
- **Models:** Full `bf16` fine-tune of `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (`USE_QWEN25 = True` switches to `Qwen2.5-0.5B/1.5B-Instruct`).
- **Quality gate:** Pass-2 vLLM teacher judge verifies faithfulness, zero hallucinated flags/APIs, zero boilerplate leak, and grounding in `THINK`.
- **Export:** In-Colab CMake build of `llama.cpp` + editable `gguf-py` install, `convert_hf_to_gguf.py --outtype f16`, then `llama-quantize` to both `Q4_K_M` and `Q8_0`.
- **Teacher actually used (`2026-12-20`):** **`Basalt v0.10.0`** serving **`jesdga/Mistral-5-Nano-Basalt`** (`Mistral-5-Nano-Preview-MXFP4.basalt`, `55.15 GiB`, **100% in VRAM**, `pcie = 0.0%`, `port 8091`, `max-running = 32`, MTP `--spec 4`, `508–535 tok/s` total on Colab G4 Blackwell).
- **Key Track 2 fixes verified live:**
  1. Prompt ends with `"\nDECISION:\n"` (no trailing space), encoded with `add_special_tokens=False` (`boundary_exact = True`, `SKIP` is 1 token: `[91799]`).
  2. Removed `stop=["\n"]` from teacher sampling (`0.0%` empty whispers across all 3 splits).
  3. Sanitized `prev_clauses` (`numpy.ndarray`) before `json.dumps()` and bounded `ThreadPoolExecutor` waves (`WAVE_SIZE = 128`, `FLUSH_EVERY = 32`).
  4. Clarified `JUDGE_SYS` so correcting a risky `THINK` plan counts as `grounded_in_think = true` (`91.9%` train kept, `79.6%` val kept, `80.4%` ood_test kept).
  5. SOTA training recipe: `EPOCHS = 5`, half-epoch `val_loss` + batched greedy `val_decision_macro_f1` (`n = 1,000`), early stopping (`patience = 3` half-epochs), `3×` `WRAP_UP` train-only upsampling, `weight_decay = 0.05`, effective batch size `32`, `8%` warmup cosine decay to `0.1×` peak LR.

### 5.1 Observed Track 2 Results (`Mistral-5-Nano` Dataset: `19,465` Verified Rows)
| Model | Best Ep | `Q4_K_M` / `Q8_0` | Val Loss | Val Macro F1 | OOD Macro F1 (`n=2,000`) | `SKIP` F1 | `INJECT` P / R / F1 | `WRAP_UP` P / R / F1 | 1-tok `SKIP` | Boilerplate | Homonym FP | Polarity Skip | Out Tokens (`p50`/`mean`/`p95`) | `coding-core-v1` F1 | `domain_warm_brain` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-0.6b` | `1.50` | `379 MB` / `610 MB` | `1.1304` | `0.8640` | `0.7841` | `0.8863` | `0.8356 / 0.6082 / 0.7040` | `0.9412 / 0.6400 / 0.7619` | `100.0%` | `0.23%` | `0.00%` | `95.28%` | `1.0 / 8.39 / 38.0` | `0.5233` (vs `0.1784`) | `0.4428` |
| `qwen3-1.7b` | `1.00` | `1056.1 MB` / `1749.5 MB` | `0.9570` | `0.8706` | `0.7879` | `0.8719` | `0.7178 / 0.7672 / 0.7417` | `0.7826 / 0.7200 / 0.7500` | `100.0%` | `0.46%` | `0.98%` | `87.23%` | `1.0 / 12.02 / 40.0` | `0.6198` (vs `0.1784`) | `0.6077` |

Sample held-out OOD `qwen3-1.7b` whispers (zero `TRIGGER:/FIX:/#ID` boilerplate):
- `machining-toolmaker-v1`: *"I need to cancel offsets before the tool change, then re-establish the work offset and feed before the next tool."*
- `ham-rf-antenna-v1`: *"I shouldn’t lay the radials flat on the ground because they lose about 5 dB, so I’ll elevate them 48 inches instead."*
- `coding-core-v1`: *"I must use fget to extract the property’s getter, not fset, because fset returns None for read-only properties and corrupts the attribute key."*

### 5.2 Promotion into `Callosa v2.0.0`, Track 2 Local `Q8_0` Results & 3-Model Evaluation
- **Promoted runtime:** Integrated natively in Rust (`src/cognitive/thalamus.rs` on branch `main`, Callosa `v2.1.0`) and Python (`callosa/thalamus.py` on branch `v1`, Callosa `v2.0.0`, with lazy `numpy`/`onnxruntime` imports, process-wide shared backend cache, serialized `_call_lock` for `-np 1` CPU `llama-server`, `loop_min_clause = 5`, `WRAP_UP` hijack guard, and `check_literal_preservation` exact `:` check). On `main`, `thalamus_training/integration/neural_thalamus.py` is retained as a standalone Python reference copy.
- **Ryzen 9 9950X `tier1_nano_int8` sweep (`downloads/tau_sweep_nano.json`):** `tau_inject = 0.35` peaks OOD Macro F1 at **`0.8068`** (`0.0%` homonym FP, `93.8%` polarity skip); `tau_inject = 0.45` (`0.8006`, `95.8%` polarity skip) serves as the universal Round 2/3 default.
- **Local Track 2 `Q8_0` + `n_probs` calibration (`cache_reuse = 0`, `n = 300` `ood_test` slice & `n = 86` Inkling OOD):** `Q4_K_M` collapsed `1.7B` greedy Inkling OOD to `0.000` F1, whereas **`qwen3-0.6b-Q8_0.gguf` (`610 MB`, `tau_inject = 0.15`)** hit **`0.7805` Macro F1**, `coding-core-v1 = 0.7013`, `domain_warm_brain = 0.6842`, Inkling OOD **`0.7805`** (`0.7500` cascade, `0.0%` homonym FP), `skip p50 = 294.6 ms`, `fire p50 = 932.0 ms`.
- **Live 3-Model Round 2/3 (`Qwen4`, `Inkling`, `Mistral-5`, `configs/neural_thalamus.toml`):** S1 Causal lifted from `0–1/8` control to `6/8` on Qwen4 (`4_hybrid_universal` & `2_conv_iv`) and Inkling (`2_conv_iv`), `5/8` on Mistral-5 (R2; `4/8` R3 with `0` early `WRAP_UP` hijacks); S2 `W4_universal_gated` achieved `4/4` walk, `4/4` solve, `0/2` false walks on Mistral-5; Homonym FP fell `−48%` to `−80%`; Polarity FP fell `−70%` to `−100%`; `6/6` forced-distractor resistance; `0` boilerplate echoes. Full tables in [`../BENCHMARK.md`](../BENCHMARK.md).

---

## 6. Track 3 — Callosa-Native Agent LoRA (`04_train_agent_lora.ipynb`)

### 6.1 Radiance Compatibility Audit (Read-Only)
| Local Model | Base HF Checkpoint | Radiance Arch | Deployment Path |
|---|---|---|---|
| `Qwen3.8-27B` (`iqr-a.yaml` / `iqr-b.yaml`) | `Qwen/Qwen3.8-27B` | `qwen35_fp8` | **In-tree runtime PEFT LoRA** (`rad_lora_source_targeted` + `plugin/lora_plain`) targeting `o_proj`/`out_proj`/`down_proj`; or `full_merge` (`q/k/v/o/gate/up/down`) + `rad-convert`. Requires `lora_bias="none"`, `use_dora=False`. |
| `Qwen4-35B-A3B` (`qwen4-35b-a3b-*.yaml`) | `Qwen/Qwen4-35B-A3B` | `qwen4exp_fp8` | Trunk QLoRA → BF16 merge → `rad-convert` (`qwen4-35b-a3b-iqr-v4.recipe` or `iq8r`). |
| `Inkling-2-Mini` (`inkling2-mini-iq4r-v4.yaml`) | `thinkingmachines/Inkling-2-Mini` | `inkling2` | Exact BF16 dequant from NVFP4/MXFP8 → LoRA → merge → `rad-convert`. |
| Fast Validation Target | `Qwen/Qwen3-8B` | HF / GGUF / vLLM | Fast `bf16` LoRA ablation prior to 27B/35B runs. |

### 6.2 Mixture & Critical Loss-Masking Rule
- **Mixture:** `40%` clean tool-use turns (no injections, no walks) + `60%` Callosa-interleaved (`20%` helpful whisper, `15%` irrelevant whisper dismissal, `15%` positive linked-fix teaser → `[walk #ID]` → post-walk action, `10%` irrelevant linked teaser → no-walk).
- **Zero-leak loss masking (`labels = -100`):** Trajectories are stored as typed segments (`system`, `user`, `assistant_model`, `callosa_injected`, `tool_response`). Each segment is tokenized **independently** so BPE merges never cross injection boundaries. Every `system`, `user`, `tool_response`, and **`callosa_injected`** segment receives `labels = -100`, verified by a mandatory pre-training assertion before step 1.
- **Held-out metrics:** Voluntary `[walk #ID]` precision/recall, template/ID echo rate (`TRIGGER:/FIX:/(#ID)`), and clean no-injection `ood_test` NLL delta vs. base model.

---

## 7. Field-Tested Colab G4 Blackwell Troubleshooting Notes

| Issue Seen on Colab (`2026-12-20`) | Root Cause | Verified Fix |
|---|---|---|
| `RuntimeError: Engine core initialization failed` in Cell 4 | Calling `torch.cuda.get_device_properties(0)` initialized CUDA in-process, forcing vLLM into `spawn` inside Python 3.13 ipykernel (hiding child traceback) | Set `os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"` **before** `from vllm import LLM` |
| `cudaErrorUnsupportedPtxVersion` inside `torch.ops._vllm_fa2_C.varlen_fwd` | Colab CUDA 13.0 / Blackwell `sm_120` driver rejected vLLM's prebuilt `flash_attn` PTX kernel; vLLM v1 ignores `VLLM_ATTENTION_BACKEND` env var | Pass `enforce_eager=True, attention_backend="TRITON_ATTN"` directly to `LLM(...)` (`15.4 s` startup, `80,896` token KV cache verified) |
| Colab G4 fallback toast (`"connected to a A100"`) | Temporary GPU pool contention on `G4` | Selecting `H100 High-RAM` or retrying can land G4 96 GB; `01_data_factory_g4.ipynb` also auto-selects `Qwen/Qwen3-32B-AWQ` (`float16`) if `< 70 GB` VRAM |
| `ValueError: Error parsing line b'\x0e'` on DeBERTa `spm.model` | `transformers` 5.x routes `DebertaV2Tokenizer` through `tiktoken` converter | Pin `'transformers==4.49.0' 'huggingface-hub<1.0'` in `02_train_tier1_onnx.ipynb` |
| `OSError: microsoft/MiniLM-L6-H384-uncased is not a valid model identifier` | Repo ID mismatch on Hugging Face | Use `cross-encoder/ms-marco-MiniLM-L6-v2` (or `cross-encoder/nli-MiniLM2-L6-H768`) |

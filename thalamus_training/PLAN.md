# Callosa 3-Track Neural Thalamus & Agent LoRA Pipeline Plan

> **Hard Safety Boundary:** Everything in this pipeline is strictly isolated inside `thalamus_training/`. Do **not** modify `configs/default.toml`, `callosa/`, running benchmarks, Docker containers, `~/.hermes`, `~/.locira`, or `.bench_cache/terminal-bench-2/`. Treat `bench_results/` and `<radiance-configs-dir>` as read-only (`?mode=ro` for SQLite).

## Track 1 Quick-Start (Run & Test First)

To get **Track 1 (CPU INT8 ONNX Cross-Encoder)** trained and benchmarked locally first (~25–32 min total Colab time, ~5–8 CUs on G4):

1. **Seed bundle (already extracted locally):**
   - `thalamus_training/seeds.jsonl.gz`
   - `thalamus_training/split_manifest.json`
   - Upload `seeds.jsonl.gz` to Google Drive at `/MyDrive/callosa_thalamus/seeds.jsonl.gz`.
2. **Generate Track 1 dataset only (`01_data_factory_g4.ipynb`, Colab G4 96 GB, ~10–12 min):**
   - In the config cell, set:
     ```python
     RUN_TRACKS = {"track1": True, "track2": False, "track3": False}
     ```
   - Outputs `thalamus_gate_{train,val,ood_test}.parquet` to Drive (checkpointed per shard; later you can flip `track2`/`track3` to `True` and re-run without redoing Track 1).
3. **Train 3-backbone Pareto ladder & export INT8 ONNX (`02_train_tier1_onnx.ipynb`, Colab G4 or L4, ~15–20 min):**
   - Trains `nano` (`cross-encoder/nli-MiniLM2-L6-H768`), `small` (`microsoft/deberta-v3-small`), and `base` (`microsoft/deberta-v3-base`).
   - Fits temperature scaling on `val`, exports opset-17 INT8 dynamic-quantized ONNX, verifies `< 1%` OOD F1 drop vs FP32, and writes:
     - `bundles/tier1_nano_int8.zip`
     - `bundles/tier1_small_int8.zip`
     - `bundles/tier1_base_int8.zip`
4. **Benchmark locally on Ryzen 9 9950X CPU (zero GPU VRAM):**
   ```bash
   .venv/bin/pip install onnxruntime tokenizers
   .venv/bin/python thalamus_training/eval_offline.py \
     --tier1-bundle thalamus_training/downloads/tier1_small_int8.zip \
     --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet
   ```
   (Or run `--baseline-only --seeds thalamus_training/seeds.jsonl.gz` immediately with no extra packages.)

---

## 1. Local Codebase, Trace & Radiance Audit Summary

### Callosa Internals & Real Trace Inventory
- **Current heuristic gate (`callosa/gate.py`):** `MetacognitiveGate` computes `similarity * trust_weight(trust_score, stage) * region_priority` against per-region `tau` thresholds with lexical Jaccard title/content dedup. It lacks semantic cross-encoding, polarity awareness against `<think>`, and hesitation/loop detection.
- **Inner-voice & verb formats (`callosa/verbs.py`, `callosa/prompts.py`, `callosa/proxy.py`):**
  - Conversational subconscious whisper: `<lead><prose>.` optionally suffixed with ` (<rel_label>: "<neighbor_title>" — [walk #<id>]).`
  - Walked-memory injection: `(Recalling from memory — walk #<id>:\n- #<id> [<region>]: <title> — <content>\n...)`
  - Inline bracket verbs: `[walk #ID]`, `[lineage #ID]`, `[recall "..."]`, `[tensions "..."]`, `[bridge "..."]`.
- **Real trace corpus across 17 `bench_results/*/run3_callosa_locira/traces/` runs:**
  - **2,655** trace files, **84,210** `subconscious_scan` events (`below_tau`: 65,354 | `no_candidates`: 13,018 | `budget`: 3,485 | `dedup`: 1,189 | `fired`: 1,050 | `cooldown`: 114).
  - **Join keys:**
    - `request_id → task_id` via each run's `proxy_metrics.jsonl` (+ parent `results.json` for short task goal, suite, category, tags, warm brain).
    - `(top_brain, top_id) → full memory content & outgoing graph edges` read-only (`file:...?mode=ro`) against each run's `locira_home/permanent/brain.db` (`items` + `LEFT JOIN lessons` + `edges`) and `project/.locira/memory.db` (fallback `bench_results/tb2_20_domain_study/domain_warm_brain/permanent/brain.db`).
- **Multi-domain memory corpus (`bench_results/multi_brains/*/*_memories.jsonl`):**
  - **32,087** structured `TRIGGER/FAILURE/FIX/VERIFY` memories across 8 domain brains: `coding-core-v1` (11,535), `chemistry-core-v1` (7,526), `electronics-diy-v1` (5,580), `cad-cadquery-v1` (2,205), `ham-rf-antenna-v1` (1,684), `machining-toolmaker-v1` (1,639), `frontend-ui-v1` (1,428), `dfm-3dprint-v1` (490).

### Radiance Configs & LoRA Deployment Audit (Read-Only)
Inspected `<radiance-configs-dir>/*.yaml`, `<models-dir>/loras/Qwen3.8-27B-opencode-adapted/`, and `<radiance-src-dir>/`:

| Local Workstation Model | Base HF Checkpoint | Radiance Arch / Format | LoRA Deployment Path in Radiance |
|---|---|---|---|
| **`Qwen3.8-27B` / Uncensored** (`iqr-a.yaml`, `iqr-b.yaml`) | `Qwen/Qwen3.8-27B` (27B dense) | `qwen35_fp8` (`.rad` IQ4R-v4) | **In-tree runtime PEFT LoRA supported** (`arch/qwen35_fp8/qwen35_fp8.cpp` calls `rad_lora_source_targeted` + `plugin/lora_plain` on rotated W8A8 trunk; standard PEFT `adapter_model.safetensors`, `lora_bias=false`, no DoRA/QA-LoRA). Targeting `o_proj`/`out_proj`/`down_proj` binds directly at runtime via `lora_plain`; full targets (`q/k/v/o/gate/up/down`, matching `Qwen3.8-27B-opencode-adapted`) can be merged to BF16 and repacked with `rad-convert`. |
| **`Qwen4-35B-A3B`** (`qwen4-35b-a3b-*.yaml`) | `Qwen/Qwen4-35B-A3B` (40L MoE, 256E top-8, GDN+QSA) | `qwen4exp_fp8` (`.rad` IQ4R-v4 / IQ8R + DFlash2) | **Merge + `rad-convert`** (`arch/qwen4exp_fp8` does not currently expose runtime LoRA). Train QLoRA/BF16 LoRA on trunk attention/GDN/shared-expert projections on G4 96 GB, merge to BF16, repack via `rad-convert` (`qwen4-35b-a3b-iqr-v4.recipe` or `iq8r`). |
| **`Inkling-2-Mini`** (`inkling2-mini-iq4r-v4.yaml`) | `thinkingmachines/Inkling-2-Mini` (24L MoE, 128E) | `inkling2` (`.rad` IQ4R-v4 + DFlash2) | **Merge + `rad-convert`** (`inkling2-mini-iq4r-v4.recipe`); upstream weights ship layers 0–19 in NVFP4 and 20–23 in MXFP8 so training requires exact BF16 dequantization first. |
| **Open-Weights Fast Target** | `Qwen/Qwen3-8B` | Standard HF / GGUF / vLLM | Fastest zero-friction `bf16` LoRA on G4 96 GB (~15–25 min) to validate the Track 3 recipe and evals before committing compute to 27B/35B. |

---

## 2. Strict Anti-Leakage OOD Split Boundaries

Every extracted seed and generated dataset record is deterministically assigned to `train`, `val`, or `ood_test` by **both `task_id` AND domain family** before leaving the workstation:

| Split | Real Trace Tasks (`task_id` — strictly disjoint) | Multi-Brain Domain Families (strictly disjoint) | Role |
|---|---|---|---|
| **`train`** (~70%) | **12 TB2 tasks:** `bn-fit-modify`, `build-cython-ext`, `chess-best-move`, `dna-assembly`, `extract-moves-from-video`, `feal-differential-cryptanalysis`, `feal-linear-cryptanalysis`, `log-summary-date-ranges`, `portfolio-optimization`, `protein-assembly`, `train-fasttext`, `video-processing`<br>**5 SWE-bench (`django` repo):** `django__django-11885`, `12155`, `12325`, `12406`, `12713` | `coding-core-v1`, `electronics-diy-v1`, `chemistry-core-v1`, `frontend-ui-v1`, `dfm-3dprint-v1` | Training for Tracks 1, 2, 3 |
| **`val`** (~15%) | **4 TB2 tasks:** `cancel-async-tasks`, `constraints-scheduling`, `fix-code-vulnerability`, `llm-inference-batching-scheduler` | `cad-cadquery-v1` *(unseen domain)* | Early stopping, checkpoint selection, Track 1 temperature scaling & threshold tuning |
| **`ood_test`** (~15%, frozen) | **4 TB2 tasks:** `configure-git-webserver`, `mcmc-sampling-stan`, `model-extraction-relu-logits`, `sparql-university` *(spans `domain_warm_brain`, `coding-core-v1`, and `Inkling-2-Mini` prose-walk traces)*<br>**5 SWE-bench (`sphinx` repo, unseen repo):** `sphinx-doc__sphinx-7590`, `7748`, `8035`, `9461`, `10673` | `machining-toolmaker-v1`, `ham-rf-antenna-v1` *(2 completely unseen domains)* | Final OOD F1, FP32-vs-INT8 parity (`< 1%` drop), Track 2 faithfulness, Track 3 walk/noise/no-injection evals, local `eval_offline.py` vs. heuristic gate |

Additional leakage guards enforced in `export_seeds.py` and re-checked in `01_data_factory_g4.ipynb`:
- Any `train`/`val` memory whose `content_hash` or normalized title appears in any `ood_test` trace is dropped from `train`/`val`.
- Zero overlap assertions on `task_id` sets and multi-brain domains across splits, logged with SHA-256 checksums in `split_manifest.json`.

---

## 3. Colab Compute Budget & Deliverables (Monthly Pool: 2,000 CUs)

| Step | File | Hardware | Est. Time | Est. CUs | Output Artifacts |
|---|---|---|---:|---:|---|
| 1 | `export_seeds.py` | Local CPU (RO) | < 1 min | 0 | `seeds.jsonl.gz`, `split_manifest.json` |
| 2 | `01_data_factory_g4.ipynb` | Colab G4 (96 GB) | 10–12 min (T1) / 25–35 min (all 3) | ~2–6 | `thalamus_gate_*.parquet`, `thalamus_distill_*.parquet`, `callosa_agent_lora_*.jsonl` |
| 3 | `02_train_tier1_onnx.ipynb` | Colab G4 or L4 | 15–20 min | ~1–4 | `tier1_{nano,small,base}_int8.zip` |
| 4 | `03_train_tier2_gguf.ipynb` | Colab G4 (96 GB) | 20–30 min | ~4–6 | `{0.6B,1.7B}-{Q4_K_M,Q8_0}.gguf`, `eval_report.json` |
| 5 | `04_train_agent_lora.ipynb` | Colab G4 (96 GB) | 25–60 min | ~5–11 | `adapter_model.safetensors`, `adapter_config.json`, optional merged/GGUF |
| 6 | `eval_offline.py` | Local Ryzen 9 9950X | < 2 min | 0 | Offline CPU latency, RSS, OOD F1 & heuristic comparison JSON/stdout |

**Total full 3-track pass:** ~12–27 CUs (~0.6–1.4% of monthly 2,000 CU budget).

---

## 4. Detailed Track Specifications

### Track 1 — Tier 1 Neural Thalamus (CPU INT8 ONNX Cross-Encoder)
- **Input (`max_length = 384`, configurable up to `512`):**
  `TASK: <short task goal> | THINK: <recent reasoning clause> [SEP] MEM (<region>): <title> — <content>`
- **Heads:**
  - `action_logits` (`[B, 3]`): `0 = SKIP_IRRELEVANT`, `1 = SKIP_COMPLIANT_OR_REDUNDANT`, `2 = INJECT_NOW`
  - `loop_risk_logit` (`[B, 1]`): binary hesitation/analysis-paralysis risk
- **Hard-Negative Strategy (within each split):**
  - Homonym collisions (`token`, `branch`, `cache`, `graph`, `build`, `key`, `async`, `lock`, `pipe`, `signal`, `window`, `index`, `state`, `hook`, `frame`, `port`, `schema`, `stream`) paired across distinct domains.
  - Minimal-pair polarity flips (`2 -> 1`): teacher rewrites only `THINK` so the agent is already compliant with `MEM`.
  - Long-reasoning loop-risk positives and productive-derivation negatives.
- **3-Backbone Pareto Ladder:**
  1. `nano`: `cross-encoder/nli-MiniLM2-L6-H768` (~23–40 MB INT8; alt `microsoft/MiniLM-L6-H384-uncased`)
  2. `small`: `microsoft/deberta-v3-small` (~65–140 MB INT8)
  3. `base`: `microsoft/deberta-v3-base` (~185 MB INT8)
- **Calibration & Export:** `bf16` training, AdamW + cosine LR (6% warmup), class-weighted focal CE (`gamma=1.5`) + pos-weighted BCE, post-hoc temperature scaling & threshold sweep on `val`, ONNX opset 17 + dynamic INT8 quantization, FP32-vs-INT8 parity check (`< 1%` OOD F1 drop).

### Track 2 — Tier 2 Neural Thalamus (Tiny Generative Contextual Distiller)
- **Output Grammar (thinking disabled → 1-token `SKIP` on CPU):**
  - `SKIP` when `action_label in {0, 1}` and `loop_risk == 0`
  - `WRAP_UP: <1 concise first-person nudge, <= 25 tokens>` when `loop_risk == 1` and `action_label != 2`
  - `INJECT: <1 conversational first-person sentence, <= 35 tokens, grounded in THINK, zero TRIGGER:/FAILURE:/FIX:/VERIFY:/#ID boilerplate>` when `action_label == 2`
- **Models:** `Qwen/Qwen3-0.6B` + `Qwen/Qwen3-1.7B` (toggleable to `Qwen/Qwen2.5-0.5B-Instruct` + `Qwen/Qwen2.5-1.5B-Instruct`).
- **Pass-2 Verification & Export:** Teacher faithfulness judge rejects unsupported claims/hallucinated flags/boilerplate leaks; CMake `llama.cpp` converts & quantizes to `Q4_K_M` and `Q8_0` GGUFs.

### Track 3 — Callosa-Native Agent Model LoRA
- **Data Mixture:** 40% clean normal coding/sysadmin/math tool-use + 60% Callosa-interleaved (20% helpful whisper adoption, 15% irrelevant whisper quiet dismissal, 15% relevant linked teaser → voluntary `[walk #ID]` → post-walk action, 10% irrelevant linked teaser → no-walk).
- **Target Profiles:** `qwen3-8b` (fast `bf16` LoRA), `qwen3.8-27b` (`radiance_runtime` `o_proj`/`out_proj`/`down_proj` vs `full_merge`), `qwen4-35b-a3b` (trunk QLoRA + `rad-convert`).
- **Critical Loss-Masking Invariant:** Segment-by-segment tokenization (`CallosaSpanMaskedCollator`) guarantees **`labels = -100`** on every `system`, `user`, `tool_response`, and **`callosa_injected`** whisper / walked-memory span, with an explicit pre-training unit self-test verifying zero injected text enters the supervised loss.
- **Compatibility:** Standard PEFT (`r=16–32`, `alpha=32–64`, `lora_bias="none"`, `use_dora=False`) for direct Radiance compatibility.

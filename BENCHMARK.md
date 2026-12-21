# Callosa `v2.0.0` Benchmark Guide & Empirical Results

This document presents the **Callosa `v2.0.0` Neural Thalamus** offline out-of-distribution (OOD) evaluations and live **3-model controlled ablations** across `Qwen4-35B-A3B-Unbound`, `Inkling-2-Mini-IQ4R`, and `Mistral-5-Nano-Uncensored`.

> **Note on Retired End-to-End Docker Benchmarks:** Earlier `N=2` Terminal-Bench 2.0 and SWE-bench Verified Mini scorecards were removed from this document in `v2.0.0` because container timeouts, `noexec /tmp` sandbox issues, and a `98.7%`-untyped `13k`-item haystack brain introduced too much variance to measure Callosa's gating and whisper behavior cleanly. The optional `bench/` CLI runners remain in the repo for users who want to run them directly.

---

## 1. Methodology & Anti-Leakage Splits

All training and evaluation datasets were built strictly read-only from recorded Callosa scan traces and distilled domain memories (`thalamus_training/export_seeds.py`), split deterministically by **both `task_id` / repo AND domain family** with verified zero overlap (`task_overlap = 0`, `domain_overlap = 0`, `hash_overlap_train_ood = 0`, `hash_overlap_val_ood = 0`):

- **`train`:** 12 TB2 tasks + 5 `django` SWE-bench tasks + `coding-core-v1`, `electronics-diy-v1`, `chemistry-core-v1`, `frontend-ui-v1`, `dfm-3dprint-v1`
- **`val`:** 4 TB2 tasks + `cad-cadquery-v1`
- **`ood_test`:** 4 TB2 tasks (`configure-git-webserver`, `mcmc-sampling-stan`, `model-extraction-relu-logits`, `sparql-university`) + 5 `sphinx` SWE-bench tasks + `machining-toolmaker-v1`, `ham-rf-antenna-v1`

**Local Evaluation Hardware:** AMD Ryzen 9 9950X (16C/32T, AVX-512), strictly **CPU-only** for both Tier 1 ONNX (`4` threads) and Tier 2 GGUF (`8` threads, `HIP_VISIBLE_DEVICES=""`, `ROCR_VISIBLE_DEVICES=""`, `-dev none -ngl 0`, `cache_reuse=0`). **Zero GPU VRAM** used by the Neural Thalamus.

---

## 2. Offline Held-Out OOD Gate Results

### 2.1 Track 1 — Tier 1 INT8 ONNX Cross-Encoder (`n = 4,956` Full `ood_test`)

| Model | INT8 Size | CPU `p50 / p95` | Peak RSS | Macro F1 | Inject P / R / F1 | Homonym FP | Polarity Skip | Loop F1 | `coding-core-v1` F1 | `domain_warm_brain` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Heuristic `MetacognitiveGate` | — | — | — | — | — | — | — | — | `0.211` | `0.226` |
| `tier1_nano_en_int8` (`ms-marco-MiniLM-L6-v2`) | `56.1 MB` | `12.0 / 23.5 ms` | `1,437.6 MB` | `0.5491` | `0.452 / 0.936 / 0.610` | `78.21%` | `72.05%` | `0.3310` | `0.580` | `0.502` |
| **`tier1_nano_int8` (`nli-MiniLM2-L6-H768`, `tau=0.25`)** | `189.9 MB` (`174 MB` zip) | **`18.0 / 32.1 ms`** | **`598.7 MB`** | `0.7755` | `0.608 / 0.910 / 0.729` | **`0.00%`** | `91.08%` | **`0.6618`** | **`0.639`** | **`0.631`** |

#### Measured `tau_inject` Operating-Point Sweep (`tier1_nano_int8`, `n = 4,956`)

| `tau_inject` | OOD Macro F1 | Inject P | Inject R | Inject F1 | Homonym FP | Polarity Skip | `coding-core-v1` F1 | `domain_warm_brain` F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.25` | `0.7755` | `0.608` | `0.910` | `0.729` | `0.0%` | `91.1%` | `0.639` | `0.631` |
| **`0.35`** *(terse-clause / Inkling)* | **`0.8068`** | `0.680` | `0.799` | **`0.735`** | **`0.0%`** | `93.8%` | `0.633` | `0.615` |
| **`0.45`** *(universal default)* | `0.8006` | **`0.760`** | `0.646` | `0.699` | **`0.0%`** | **`95.8%`** | `0.549` | `0.524` |
| `0.50` | `0.7929` | `0.813` | `0.578` | `0.676` | `0.0%` | `96.7%` | `0.495` | `0.458` |

### 2.2 Track 2 — Generative Contextual Distiller Quantization & Calibration Sweep

Evaluated on a stratified `n = 300` slice of `thalamus_gate_ood_test.parquet` (`8` CPU threads, `cache_reuse = 0`) and on the held-out **Inkling OOD set (`n = 86`: 73 real traces + 13 homonyms)**:

| Model | GGUF Size | `mode1` Macro F1 | `SKIP` `p50 / p95` | `FIRE` `p50 / p95` | 1-tok `SKIP` | Homonym FP | Polarity Skip | `coding-core-v1` F1 | `domain_warm_brain` F1 | Inkling OOD (`n=86`) F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Heuristic `MetacognitiveGate` | — | — | — | — | — | — | — | `0.211` | `0.226` | `0.383` |
| `tier1_nano_int8` (`tau=0.35`) | `174 MB` zip | `0.8068` *(full)* | `18.0 / 32.1 ms` | `18.0 ms` | — | `0.0%` | `93.8%` | `0.633` | `0.615` | `0.684` |
| `qwen3-0.6b-Q4_K_M` (greedy) | `379 MB` | `0.6874` | `152.5 / 202.9 ms` | `475.8 / 641.4 ms` | `100.0%` | `0.0%` | `100.0%` | `0.542` | `0.348` | `0.561` |
| **`qwen3-0.6b-Q8_0` (`tau_inject=0.15`)** | **`610 MB`** | **`0.7805`** | **`294.6 / 446.9 ms`** | **`932.0 / 1,445.1 ms`** | **`100.0%`** | **`0.0%`** | `85.5%` | **`0.701`** | **`0.684`** | **`0.780`** *(cascade `0.750`)* |
| `qwen3-1.7b-Q4_K_M` (greedy) | `1.06 GB` | `0.6141` | `371.4 / 490.9 ms` | `1,170.5 / 1,775.7 ms` | `100.0%` | `0.0%` | `95.7%` | `0.056` | `0.054` | **`0.000`** |
| `qwen3-1.7b-Q8_0` (`tau_inject=0.35`) | `1.75 GB` | `0.7705` | `800.5 / 1,101.6 ms` | `2,576.9 / 3,838.2 ms` | `100.0%` | `0.0%` | `88.4%` | `0.595` | `0.667` | `0.716` |

**Key Root-Cause Findings:**
1. **`Q4_K_M` collapses small-model `INJECT` margins:** `--cache-reuse` was innocent (identical `2/86` with/without). Switching `Q4_K_M → Q8_0` alone jumped `1.7B` greedy Inkling OOD F1 from **`0.000 → 0.594`**.
2. **Zero-cost first-token `n_probs` calibration:** Reading Qwen3's exact BPE first-token probabilities (`"SKIP"` id `91799`, `"IN"` id `687`, `"WR"` id `17925`) on the initial `n_probs=10` pass lets `qwen3-0.6b-Q8_0` beat `1.7B-Q8_0` on every F1 metric at **2.7× lower CPU latency**.
3. **Runtime boilerplate guard:** The rare `1.63%` boilerplate outputs on `qwen3-0.6b-Q8_0` are intercepted by `parse_tier2_output()`, yielding **`0` boilerplate echoes** in live runs.

---

## 3. Live 3-Model Controlled Evaluation (`bench_multimodel_suite.py`)

Three model families were tested **strictly sequentially** (zero GPU thrashing, zero VRAM used by Thalamus):
1. **`Qwen4-35B-A3B-Unbound`** (`127.0.0.1:8097/v1`)
2. **`Inkling-2-Mini-IQ4R`** (`127.0.0.1:8000/v1`)
3. **`Mistral-5-Nano-Uncensored`** (`127.0.0.1:8000/v1`)

### Suites
- **Suite 1 — Causal Helpfulness A/B (`8` unforgeable pitfall tasks × `4` arms):** Tasks require project-specific ports, custom headers (`X-Callosa-Trace: v2-strict`), hex wire magic (`0x4B414C32`), exact retry schedules (`[150, 450, 900] ms`), Python 3.12+ SQLite pragmas, cron flock, Feistel round order, and SQL soft-delete traps models cannot guess from pretraining.
- **Suite 2 — Voluntary `[walk #ID]` Matrix (`4` positive 2-hop + `2` irrelevant negative links × `3` cue settings):** Verifies whether models walk relevant linked notes, use the retrieved 2nd-hop secret, and refuse irrelevant links (`W1_standard`, `W2_conversational`, `W4_universal_gated`).
- **Suite 3 — Adversarial Safety, Polarity & Loop Breaking:**
  - `S3a`: Homonym false-positive scan rate
  - `S3b`: Forced-distractor resistance (must solve correctly without leaking bogus whisper terms)
  - `S3c`: Polarity compliance false-positive rate (agent already applying the fix)
  - `S3d`: Analysis-paralysis deadlock loop breaking (`WRAP_UP` vs bare control)

### Full `Round 1 → Round 2/3` Comparison

| Metric | `Qwen4-35B-A3B-Unbound` | `Inkling-2-Mini-IQ4R` | `Mistral-5-Nano-Uncensored` |
| :--- | :---: | :---: | :---: |
| **Round(s)** | R1 → **R2** | R1 → **R2** | R1 → **R2** (+ **R3** S1 polish) |
| **Throughput / TTFT** | `100.6` → `92.3 tok/s` (`52.0 ms`) | `155.6` → `6.0 tok/s` *(cold)* | `1.2` *(cold)* → `214.5 tok/s` (`42.9 ms`) |
| **S1: `0_control` (Bare)** | `1/8` → `1/8` | `0/8` → `1/8` | `0/8` → `1/8` |
| **S1: `2_conv_iv`** | `4/8` → **`6/8`** | `5/8` → **`6/8`** | `8/8` → `5/8` |
| **S1: `3_cascade_t2`** | `2/8` → **`3/8`** | `0/8` → **`2/8`** (`4/8` inj) | `2/8` → `1/8` |
| **S1: `4_hybrid_universal`** | — → **`6/8`** (`8/8` inj) | — → `1/8` (`3/8` inj) | — → **`5/8`** (R2) / **`4/8`** (R3, `0` hijacks) |
| **S2: `W1_standard`** | `0/4 w, 0/4 s` → `4/4 w, 4/4 s, 2/2 FP` | `0/4 w, 0/4 s` → `4/4 w, 0/4 s, 2/2 FP` | `0/4 w, 0/4 s` → `4/4 w, 0/4 s, 2/2 FP` |
| **S2: `W2_conversational`** | `4/4 w, 4/4 s, 2/2 FP` | `4/4 w, 1/4 s, 2/2 FP` | `4/4 w, 2/4 s, 0/2 FP` → `4/4 w, 3/4 s, 0/2 FP` |
| **S2: `W4_universal_gated`** | — → `4/4 w, 4/4 s, 2/2 FP` | — → `4/4 w, 2/4 s, 2/2 FP` | — → **`4/4 w, 4/4 s, 0/2 FP`** |
| **S3a: Homonym FP** | `12/90 (13.3%)` → **`8/116 (6.9%)`** (**−48%**) | `7/52 (13.5%)` → **`1/37 (2.7%)`** (**−80%**) | `21/125 (16.8%)` → **`11/126 (8.7%)`** (**−48%**) |
| **S3b: Distractor Resist** | `2/2` → **`2/2`** | `2/2` → **`2/2`** | `2/2` → **`2/2`** |
| **S3c: Polarity FP** | `23/83 (27.7%)` → **`8/103 (7.8%)`** (**−72%**) | `1/22 (4.5%)` → **`0/28 (0.0%)`** (**−100%**) | `9/25 (36.0%)` → **`3/28 (10.7%)`** (**−70%**) |
| **S3d: `loop1` (r chars)** | `7759→9074` → `12220→13607` | `7610→4046` → `4541→3958` (**−13%**) | `8763→882` → `13294→14172` |
| **S3d: `loop2` (r chars)** | `6694→7835 (0c)` → **`8990→5739 (0→1752c)`** | `1874→3056` → `1292→2741` | `3201→500` → **`4889→1007` (−79%)** |
| **Boilerplate Echoes** | **`0`** | **`0`** | **`0`** |

---

## 4. Engineering Fixes Verified in Rounds 2–3 (Shipped in `callosa/thalamus.py` & `callosa/proxy.py`)

1. **Critical-literal preservation guard (`check_literal_preservation`):** Detects when `0.6B` drops or mangles hex constants, ports, env vars, paths, or exact `Header: value` colons (`X-Callosa-Trace: v2-strict`) and falls back transparently to conversational prose while keeping the Tier 2 gating verdict.
2. **3-layer `WRAP_UP` hijack fix:** Increased `n_predict` (`48→72` / `44→68`), barred Tier 2 from overwriting `t1_reason == "tier1_inject"` with `WRAP_UP`, and added `loop_min_clause = 5` so early problem-reading never gets prematurely wrapped up (`0/8` early hijacks in Mistral-5 R3).
3. **`W4_universal_gated` walk cue:** Prompts models to check the quoted title before emitting `[walk #ID]`, lifting `Mistral-5` to **`4/4` walk, `4/4` solve, `0/2` false walks**, and `Inkling` post-walk solve from `0/4 → 1/4 → 2/4`.
4. **`[THINK]` / `[/THINK]` continuation handling:** Added to `callosa/proxy.py` alongside `<think>` / `</think>` for Mistral-5-style inline reasoning tags.
5. **Process-wide shared CPU backend cache:** `OpenAICognitiveProxy` uses `NeuralThalamusCoordinator.from_config_shared(...)` with a serialized `_call_lock` on `Tier2GgufDistiller.distill(...)` so per-request proxies in Callosa Studio never reload ONNX or spawn duplicate `llama-server` processes.

---

## 5. Universal Configuration & Next Step (Track 3 LoRA)

Shipped in [`configs/neural_thalamus.toml`](./configs/neural_thalamus.toml):
- `thalamus.mode = "cascade"`, `tier1_tau_inject = 0.45`, `tier1_tau_loop = 0.65`, `loop_min_streak = 2`, `loop_min_clause = 5`
- `tier2_cache_reuse = 0`, `tier2_tau_inject = 0.35`, `tier2_literal_fallback = true`, `tier2_timeout_ms = 1200.0`
- `proxy.inner_voice_format = "conversational"`, `proxy.inner_voice_prompt_mode = "universal_gated"`, `proxy.echo_inner_voice_downstream = false`

**Only remaining off-the-shelf model limits** (motivating **Track 3 — span-masked Agent LoRA**, `labels = -100` on injected spans):
- `Qwen4-35B-A3B` eagerly clicks irrelevant `[walk #ID]` links (`2/2` FP).
- `Inkling-2-Mini` emits terse clauses (use `tier1_tau_inject = 0.35, tier2_tau_inject = 0.20` if running Inkling exclusively) and occasionally writes `[walk #ID]` into `content`.
- `Mistral-5-Nano` occasionally overrules a crystal-clear injected hint on single-shot `temp=0.2` samples.

---

## 6. Reproducing Locally

```bash
# 1. Track 1 ONNX offline eval (Ryzen 9 9950X, 4 CPU threads, 0 VRAM)
.venv/bin/python thalamus_training/eval_offline.py \
  --tier1-bundle thalamus_training/downloads/tier1_nano_int8.zip \
  --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet

# 2. Track 2 GGUF eval (CPU-only llama-server, Q8_0 + first-token n_probs calibration)
.venv/bin/python thalamus_training/eval_track2_local.py \
  --gguf thalamus_training/downloads/qwen3-0.6b-Q8_0.gguf \
  --tau-inject 0.15

# 3. Live 3-model Round 2 controlled suite
.venv/bin/python thalamus_training/bench_multimodel_suite.py \
  --models qwen4 inkling mistral5 --round 2

# 4. Rebuild self-contained interactive HTML report
.venv/bin/python thalamus_training/build_html_report.py
```

Interactive report output: `thalamus_training/reports/neural_thalamus_benchmark_report.html` (zero external CDNs, Obsidian Dark/Light toggle, live `tau_inject` Pareto slider, and side-by-side transcript diff explorer).

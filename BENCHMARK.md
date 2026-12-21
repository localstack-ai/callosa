# Callosa Benchmarks

Simple summary of **Callosa v2.1** CPU-only Neural Thalamus results across `Qwen4-35B-A3B-Unbound`, `Inkling-2-Mini-IQ4R`, and `Mistral-5-Nano-Uncensored`.

> Tested strictly CPU-only on Ryzen 9 9950X (`0` GPU VRAM). Earlier `N=2` Docker benchmarks were retired due to container noise.

## 1. Offline CPU Filter (`ood_test`, `n = 4,956`)

Splits have zero task, domain, or memory-hash overlap (`train` / `val` / `ood_test`).

| Model | Size | CPU p50 / p95 | Macro F1 | Homonym FP | Polarity Skip | `coding-core-v1` F1 | `domain_warm_brain` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keyword gate (baseline) | — | — | — | — | — | `0.211` | `0.226` |
| `tier1_nano_en_int8` (`ms-marco`) | `56.1 MB` | `12.0 / 23.5 ms` | `0.5491` | `78.21%` | `72.05%` | `0.580` | `0.502` |
| **`tier1_nano_int8` (`nli-MiniLM2`, `tau=0.35`)** | `174 MB` zip | **`18.0 / 32.1 ms`** | **`0.8068`** | **`0.0%`** | **`93.8%`** | **`0.633`** | **`0.615`** |
| **`tier1_nano_int8` (`tau=0.45`, default)** | `174 MB` zip | **`18.0 / 32.1 ms`** | `0.8006` | **`0.0%`** | **`95.8%`** | `0.549` | `0.524` |

## 2. Offline CPU Sentence Writer (`n = 300` OOD + `n = 86` Inkling OOD)

| Model | GGUF | Macro F1 | `SKIP` p50 | `FIRE` p50 | Homonym FP | Inkling OOD F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3-0.6b-Q4_K_M` | `379 MB` | `0.6874` | `152.5 ms` | `475.8 ms` | `0.0%` | `0.561` |
| **`qwen3-0.6b-Q8_0` (`tau=0.15`)** | **`610 MB`** | **`0.7805`** | **`294.6 ms`** | **`932.0 ms`** | **`0.0%`** | **`0.780`** |
| `qwen3-1.7b-Q4_K_M` | `1.06 GB` | `0.6141` | `371.4 ms` | `1,170.5 ms` | `0.0%` | `0.000` |
| `qwen3-1.7b-Q8_0` (`tau=0.35`) | `1.75 GB` | `0.7705` | `800.5 ms` | `2,576.9 ms` | `0.0%` | `0.716` |

- `Q4_K_M` breaks small-model `INJECT` margins; **`qwen3-0.6b-Q8_0`** with first-token `n_probs` calibration beats `1.7B-Q8_0` at **2.7× lower CPU latency**.

## 3. Live 3-Model Tests (R1 → R2/R3)

| Test | `Qwen4-35B-A3B` | `Inkling-2-Mini` | `Mistral-5-Nano` |
| :--- | :---: | :---: | :---: |
| **Hidden traps (`S1` bare → Callosa)** | `1/8` → **`6/8`** | `1/8` → **`6/8`** | `1/8` → **`5/8`** *(R1: `8/8`; R3: `4/8`, `0` hijacks)* |
| **Voluntary `[walk #ID]` (`W4`)** | `4/4 w, 4/4 s, 2/2 FP` | `4/4 w, 2/4 s, 2/2 FP` | **`4/4 w, 4/4 s, 0/2 FP`** |
| **Wrong-topic FP (`S3a`)** | `13.3%` → **`6.9%` (`−48%`)** | `13.5%` → **`2.7%` (`−80%`)** | `16.8%` → **`8.7%` (`−48%`)** |
| **Redundant reminders (`S3c`)** | `27.7%` → **`7.8%` (`−72%`)** | `4.5%` → **`0.0%` (`−100%`)** | `36.0%` → **`10.7%` (`−70%`)** |
| **Distractor resistance (`S3b`)** | **`2/2`** | **`2/2`** | **`2/2`** |
| **Loop reduction (`S3d` best)** | `loop2`: `0 → 1,752` char answer | `loop1`: **`−13%`** chars | `loop2`: **`−79%`** (`4,889 → 1,007`) |
| **Boilerplate leaks** | **`0`** | **`0`** | **`0`** |

## Default Settings

`mode = "cascade"`, `tier1_tau_inject = 0.45` (`0.35` for Inkling), `tier1_tau_loop = 0.65`, `loop_min_streak = 2`, `loop_min_clause = 5`, `tier2_cache_reuse = 0`, `tier2_tau_inject = 0.35`, `tier2_literal_fallback = true`, `inner_voice_prompt_mode = "universal_gated"`.

## Run Locally

```bash
.venv/bin/python thalamus_training/eval_offline.py \
  --tier1-bundle thalamus_training/downloads/tier1_nano_int8.zip \
  --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet
.venv/bin/python thalamus_training/eval_track2_local.py \
  --gguf thalamus_training/downloads/qwen3-0.6b-Q8_0.gguf --tau-inject 0.15
.venv/bin/python thalamus_training/bench_multimodel_suite.py --models qwen4 inkling mistral5 --round 2
.venv/bin/python thalamus_training/build_html_report.py
```

Interactive HTML report: `thalamus_training/reports/neural_thalamus_benchmark_report.html`.

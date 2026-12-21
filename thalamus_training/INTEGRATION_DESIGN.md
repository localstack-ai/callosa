# Neural Thalamus Integration Design

> **Status:** Live natively in Rust ([`src/cognitive/thalamus.rs`](../src/cognitive/thalamus.rs), Callosa `v2.1.0`) and Python (`callosa/thalamus.py` on branch `v1`). `thalamus_training/integration/neural_thalamus.py` is kept here as a reference copy.

## Operating Modes (`[thalamus].mode`)

| Mode | Behavior |
| :--- | :--- |
| `off` | Keyword gate only |
| `shadow` | Logs Tier 1 scores without changing decisions |
| `tier1` | Uses CPU INT8 ONNX (`~18 ms`, 0 VRAM) to gate injections |
| `cascade` *(default)* | Tier 1 filters first; Tier 2 GGUF runs only on `INJECT` or loop streak |

All modes fail open to the keyword gate on timeout or error.

## Default Settings (`configs/neural_thalamus.toml`)

```toml
[thalamus]
mode = "cascade"
tier1_bundle_path = "thalamus_training/downloads/tier1_nano_int8.zip"
tier1_threads = 4
tier1_tau_inject = 0.45          # use 0.35 for Inkling-2-Mini
tier1_tau_loop = 0.65
loop_min_streak = 2
loop_min_clause = 5              # avoids early WRAP_UP during problem reading
tier2_gguf_path = "thalamus_training/downloads/qwen3-0.6b-Q8_0.gguf"
tier2_cache_reuse = 0
tier2_tau_inject = 0.35
tier2_literal_fallback = true    # keeps exact hex/port/env/header literals
tier2_threads = 8
tier2_timeout_ms = 1200.0
fallback_to_heuristic = true
```

## Key `tau_inject` Points (`tier1_nano_int8`, `n = 4,956`)

| `tau_inject` | Macro F1 | Inject P / R | Homonym FP | Polarity Skip |
| :---: | :---: | :---: | :---: | :---: |
| `0.25` | `0.7755` | `0.608 / 0.910` | `0.0%` | `91.1%` |
| `0.35` | **`0.8068`** | `0.680 / 0.799` | `0.0%` | `93.8%` |
| `0.45` *(default)* | `0.8006` | `0.760 / 0.646` | `0.0%` | `95.8%` |
| `0.60` | `0.7506` | `0.898 / 0.423` | `0.0%` | `98.7%` |

## Unit Tests

```bash
.venv/bin/python -m unittest -v thalamus_training/integration/test_neural_thalamus.py
```

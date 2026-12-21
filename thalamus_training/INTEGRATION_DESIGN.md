# Callosa Neural Thalamus — Integration Design (`thalamus_training/integration/`)

> **Promotion Status (`Callosa v2.1.0`):** Integrated natively in Rust ([`src/cognitive/thalamus.rs`](../src/cognitive/thalamus.rs) on branch `main`, wired into `src/config.rs`, `src/cognitive/prompts.rs`, `src/cognitive/verbs.rs`, `src/locira.rs`, `src/proxy.rs`, `src/state.rs`, and Callosa Studio `/studio`) and in Python (`callosa/thalamus.py` on branch `v1`, `v2.0.0`). On `main`, `thalamus_training/integration/neural_thalamus.py` is a standalone Python reference copy synced with `v1:callosa/thalamus.py`.

## 1. Architecture & Two Surgical Seams

The coordinator runs strictly on **CPU (zero GPU VRAM)** behind a single feature flag (`[thalamus].mode`):
- `"off"` (default): Zero overhead, exact existing heuristic behavior.
- `"shadow"`: Runs Tier 1 ONNX asynchronously, logs `thalamus_*` telemetry on `subconscious_scan`, **never alters** the live gate decision.
- `"tier1"`: Replaces `MetacognitiveGate`'s threshold verdict on eligible scans (`normalized_ratio >= tier1_prefilter_ratio`), with automatic fail-open fallback to the heuristic decision on timeout or error.
- `"cascade"`: Runs **Tier 1 (`~18 ms` CPU)** on every eligible scan, and invokes **Tier 2 GGUF (`Qwen3-0.6B`/`1.7B` CPU AVX-512)** *only* when Tier 1 approves `INJECT_NOW` or triggers consecutive `loop_streak >= loop_min_streak`.

```mermaid
flowchart LR
    S["callosa/proxy.py\n_harvest_scan (L1186-1218)"] --> H["MetacognitiveGate\n(dedup, cooldown, budget, ratio)"]
    H -->|"candidates + heuristic verdict"| C["NeuralThalamusCoordinator\n(bounded 1-worker executor + timeout)"]
    C -->|"ratio >= prefilter_ratio\ntop-K"| T1["Tier1OnnxScorer\ntier1_nano_int8.zip\n(4 CPU threads, ~18 ms p50)"]
    T1 -->|"mode=shadow"| TEL["subconscious_scan\nadditive thalamus_* keys"]
    T1 -->|"mode=tier1"| G{"action == INJECT_NOW?"}
    T1 -->|"mode=cascade &\n(INJECT or loop_streak >= 2)"| T2["Tier2GgufDistiller\nQwen3-0.6B/1.7B Q4_K_M\n(8 CPU threads, 0 VRAM)"]
    T2 -->|"INJECT: 1-sentence prose\n(zero boilerplate guard)"| CI["_commit_intuition (L1124-1184)\npreserves linked [walk #ID] suffix"]
    T2 -->|"WRAP_UP: nudge"| CI
    T2 -->|"SKIP"| DROP["Suppress injection"]
    T2 -->|"boilerplate / timeout"| FB["Fail-open fallback\nto Tier 1 / heuristic"]
```

---

## 2. Exact Future Wiring Plan (When Approved)

| File | Location | Change |
|---|---|---|
| `callosa/config.py` | `CallosaConfig` | Add `thalamus: ThalamusConfig = Field(default_factory=ThalamusConfig)` (imports from `thalamus` module once promoted out of `thalamus_training/integration/`). |
| `callosa/models.py` | `GateDecision` | Keep `fire`, `reason`, `winner` unchanged; optionally extend `reason` `Literal` (or keep `thalamus_reason` purely in telemetry for backwards compatibility). |
| `callosa/proxy.py` | `_harvest_scan` (`L1186–1218`) | Construct `ThalamusCandidateInput` from top candidates, call `t_dec = await coordinator.evaluate_async(...)`, merge `t_dec.to_telemetry()` into `scan_payload`, and (when `mode in {"tier1", "cascade"}`) return `t_dec.winner.raw_ref` if `t_dec.fire` else `None`. Pass `t_dec` forward to `_commit_intuition`. |
| `callosa/proxy.py` | `_commit_intuition` (`L1124–1184`) | If `t_dec.distilled_whisper` is non-empty, use it as the first-person body in place of raw `format_intuition_inner_voice(...)` **while still appending** Callosa's linked-fix teaser `(linked fix: "<title>" — [walk #ID])` when `bridge.get_top_linked_neighbor(winner_item.id)` exists. If `t_dec.wrap_up_nudge` is non-empty, inject it directly as a short inner-voice nudge. |
| `callosa/prompts.py` | `format_intuition_inner_voice` | No breaking change; add optional helper to format the `(linked fix: "..." — [walk #ID])` suffix cleanly for distilled whispers. |

---

## 3. Promoted `configs/neural_thalamus.toml` `[thalamus]` Defaults (`Callosa v2.0.0`)

```toml
[thalamus]
mode = "cascade"                                                # "off" | "shadow" | "tier1" | "tier2" | "cascade"
tier1_bundle_path = "thalamus_training/downloads/tier1_nano_int8.zip"
tier1_threads = 4
tier1_tau_inject = 0.45                                         # Universal default (use 0.35 for terse Inkling clauses)
tier1_tau_loop = 0.65
tier1_prefilter_ratio = 0.35                                    # Skip ONNX on very low-similarity candidates
tier1_top_k = 3
tier1_timeout_ms = 60.0                                         # Fail-open to heuristic if exceeded
loop_min_streak = 2                                             # Consecutive high-loop scans before WRAP_UP
loop_min_clause = 5                                             # Prevents early WRAP_UP hijacks during problem reading
tier2_gguf_path = "thalamus_training/downloads/qwen3-0.6b-Q8_0.gguf"
tier2_server_url = ""
tier2_llama_server_bin = ""
tier2_ctx_size = 2048
tier2_cache_reuse = 0                                           # Lossless exact prefix caching
tier2_tau_inject = 0.35                                         # First-token P("IN") calibration override
tier2_literal_fallback = true                                   # Preserves exact hex/port/env/Header: value literals
tier2_threads = 8
tier2_timeout_ms = 1200.0                                       # Matches qwen3-0.6b-Q8_0 FIRE p50 (~932 ms)
fallback_to_heuristic = true
```

---

## 4. Measured Ryzen 9 9950X `tau_inject` Operating-Point Sweep

Full held-out `thalamus_gate_ood_test.parquet` (`n = 4,956`, `tier1_nano_int8.zip`, `4` CPU threads, `action_temperature = 0.9509`, raw data in `thalamus_training/downloads/tau_sweep_nano.json`):

| `tau_inject` | OOD Macro F1 | Inject P | Inject R | Inject F1 | Homonym FP | Polarity Skip | `coding-core-v1` F1 | `domain_warm_brain` F1 | Recommended Profile |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.25` | `0.7755` | `0.608` | `0.910` | `0.729` | `0.0%` | `91.1%` | `0.639` | `0.631` | High-recall (original `val` opt) |
| **`0.35`** | **`0.8068`** | **`0.680`** | **`0.799`** | **`0.735`** | **`0.0%`** | **`93.8%`** | **`0.633`** | **`0.615`** | **Balanced default (`+3.1` macro F1)** |
| `0.45` | `0.8006` | `0.760` | `0.646` | `0.699` | `0.0%` | `95.8%` | `0.549` | `0.524` | Strict-precision (fewer interrupts) |
| `0.50` | `0.7929` | `0.813` | `0.578` | `0.676` | `0.0%` | `96.7%` | `0.495` | `0.458` | Conservative / low-noise |
| `0.55` | `0.7739` | `0.857` | `0.499` | `0.631` | `0.0%` | `97.9%` | `0.348` | `0.397` | Very conservative |
| `0.60` | `0.7506` | `0.898` | `0.423` | `0.575` | `0.0%` | `98.7%` | `0.201` | `0.276` | Ultra-conservative |
| `0.65` | `0.7319` | `0.925` | `0.372` | `0.531` | `0.0%` | `98.9%` | `0.087` | `0.166` | High-certainty only |
| `0.75` | `0.7172` | `0.964` | `0.331` | `0.493` | `0.0%` | `99.4%` | `0.015` | `0.051` | Extreme precision |

Baseline heuristic `MetacognitiveGate` on the same slice: `coding-core-v1` `F1 = 0.211` (`P=0.551, R=0.131`), `domain_warm_brain` `F1 = 0.226` (`P=0.708, R=0.134`).

---

## 5. 4-Stage Rollout & Verification Plan

1. **Stage 1 — `shadow` mode:** Wire seams behind `mode = "shadow"`. Run a live benchmark slice and compare `thalamus_p_inject`, `thalamus_action`, and `thalamus_latency_ms` against heuristic decisions. Verify zero regression in wall-clock time, task score, or memory errors.
2. **Stage 2 — `tier1` active (`tau = 0.35`, A/B vs. `0.45`):** Enable Tier 1 gating on `coding-core-v1` and `domain_warm_brain`. Measure false-interrupt drop, task pass rate, and average `subconscious_scan` latency (`target p50 < 25 ms`).
3. **Stage 3 — `cascade` (`tier1` + Track 2 GGUF):** Add `qwen3-0.6b-Q4_K_M.gguf` or `qwen3-1.7b-Q4_K_M.gguf` (CPU only, 0 VRAM). Verify boilerplate echo rate `<= 1%`, first-person whisper naturalness, and `WRAP_UP` loop recovery rate.
4. **Stage 4 — Track 3 Callosa-Native Agent LoRA:** Once Whisper/Walk data scales, deploy segment-masked (`labels = -100`) LoRA adapter on `Qwen3.8-27B` via Radiance `lora_plain` to unlock voluntary `[walk #ID]` calls and zero template imitation.

## 6. Local Verification
```bash
.venv/bin/python -m unittest -v thalamus_training/integration/test_neural_thalamus.py
```

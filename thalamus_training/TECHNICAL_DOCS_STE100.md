# Callosa Training Pipeline — Technical Docs (ASD-STE100)

## 1. Purpose
This document describes the three-track training pipeline in `thalamus_training/`. Data generation and training run on Google Colab GPUs. No local GPU trains models.

> **WARNING:** Do not change running benchmarks, Docker containers, `~/.hermes`, `~/.locira`, or `.bench_cache/terminal-bench-2/`. Do not commit `.jsonl.gz`, `.parquet`, `.onnx`, `.gguf`, `.safetensors`, or `.zip` files.

## 2. Pipeline Tracks
- **Track 1 (Tier 1 Filter):** A small CPU cross-encoder in INT8 ONNX format. It rejects wrong-topic homonyms, skips compliant thoughts, and detects loops.
- **Track 2 (Tier 2 Writer):** A small language model (`0.6B` to `1.7B`) in GGUF format. It outputs one `SKIP` token or one short first-person sentence.
- **Track 3 (Agent LoRA):** A PEFT LoRA adapter for the main model. It teaches natural whisper use and targeted `[walk #ID]` lookups.

## 3. Seed Extraction (`export_seeds.py`)
1. Run `.venv/bin/python thalamus_training/export_seeds.py`.
2. The script reads `2,674` trace files (`85,634` scan events) and `8` domain brains in read-only mode (`?mode=ro`).
3. The script removes all `train` and `val` items that match any `ood_test` hash or title.
4. The script writes `seeds.jsonl.gz` (`10.92 MB`, `17,518` rows) and `split_manifest.json`.
5. Verified overlaps: `task_overlap = 0`, `domain_overlap = 0`, `hash_overlap_train_ood = 0`, `hash_overlap_val_ood = 0`.

## 4. Colab Data Factory (`01_data_factory_g4.ipynb`)
- Run `Qwen/Qwen3-32B` in vLLM on Colab G4 (`96 GB` VRAM).
- Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before importing `vllm`.
- Pass `enforce_eager=True` and `attention_backend="TRITON_ATTN"`.
- Saved shards resume from `/content/drive/MyDrive/callosa_thalamus/shards_v1/`.

## 5. Track 1 — CPU INT8 ONNX (`02_train_tier1_onnx.ipynb`)
- Input max length is `384` tokens: `TASK: <goal> | THINK: <clause> [SEP] MEM (<region>): <title> — <content>`.
- Outputs: `action_logits` (`0` irrelevant, `1` compliant, `2` inject) and `loop_risk_logit` (`0` progress, `1` loop).
- Pin `'transformers==4.49.0' 'huggingface-hub<1.0'` for DeBERTa. Quantize only `MatMul` ops to INT8.
- **Winner (`ood_test`, `n = 4,956` on Ryzen 9 9950X, 4 CPU threads, 0 VRAM):** `nli-MiniLM2-L6-H768` (`174 MB` zip) runs in `17.97 ms` p50, gets `0.7755` F1 (`0.8068` at `tau=0.35`), `0.00%` homonym FP, and `91.08%` polarity skip.

## 6. Track 2 — CPU GGUF (`03_train_tier2_gguf.ipynb`)
- Train `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` in `bfloat16` with thinking turned off (`19,465` rows, `0.0%` empty whispers).
- Outputs: `SKIP` (1 token), `WRAP_UP: <nudge>`, or `INJECT: <one sentence>`.
- Export `Q4_K_M` and `Q8_0` with `llama.cpp`.
- **Winner locally:** `qwen3-0.6b-Q8_0.gguf` (`610 MB`, `cache_reuse = 0`, `tau_inject = 0.15`) gets `0.7805` OOD F1, `0.780` Inkling OOD F1, `0.0%` homonym FP, and `294.6 ms` SKIP p50. Do not use `Q4_K_M` on small models.

## 7. Track 3 — Agent LoRA (`04_train_agent_lora.ipynb`)
- Use `40%` clean tool-use turns and `60%` Callosa turns (helpful, noise, positive walk, negative no-walk).
- Set `labels = -100` on all `system`, `user`, `tool_response`, and `callosa_injected` tokens.
- Keep `lora_bias = "none"` and `use_dora = False` for Radiance.
- Targets: `qwen3-8b`, `qwen3.8-27b`, and `qwen4-35b-a3b`.

## 8. Local Test and GPU Release
```bash
.venv/bin/pip install onnxruntime tokenizers
.venv/bin/python thalamus_training/eval_offline.py \
  --tier1-bundle thalamus_training/downloads/tier1_nano_int8.zip \
  --parquet thalamus_training/downloads/thalamus_gate_ood_test.parquet
```
After Colab finishes and saves to Drive, click **Runtime → Disconnect and delete runtime**. Check **Manage sessions** to confirm zero active GPUs.

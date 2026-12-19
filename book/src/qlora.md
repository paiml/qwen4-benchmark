# QLoRA Lane Status

Per contract `contracts/qwen4-benchmark-v1.yaml` and P0-8, the QLoRA training lane is gated on Phase 0 probes verifying staged Qwen4-35B-A3B safetensors weights, aarch64 CUDA `torch`, `bitsandbytes`, and `transformers` `qwen4exp` architecture support.

## Generated QLoRA Status Table

{{#include ../generated/qlora-status.md}}

## Committed `gx10-gb10-128g` Layer-Level QLoRA Receipts

Interleaved ABAB Tensor Core NF4 + LoRA layer receipts (full-model Qwen4-35B-A3B end-to-end training lane remains gated on Pillar 1 / safetensors staging):

- Competitor baseline (`PyTorch + PEFT + bitsandbytes`): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-competitor-baseline-gx10.json` (`c381cb05cc57b6b0a97425d96bc7576a2578fc6c7213a882c574779dd55ccb92`)
- Interleaved head-to-head (`Qwen4QloraTensorCoreLayer` vs `bitsandbytes`): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-head2head-v2-gx10.json` (`f2fa0e0d9d9934bfb78b7168e11cc9188594fa4c81a2ebf24b5ea11e3fa92e8e`)
- GB10 `sm_121a` PTX parity receipt: `evidence/receipts/gx10-qwen4-20pct-faster/q4-gb10-ptx-parity-receipt.json` (`8b063c3e19c99b045d69142e3fc348facfea6833fce296997c634bdb3117e2df`)
- Live `origin/main` (`e44a54166e`) `apr finetune --qlora --steps 50 --max-seq-len 512 --rank 16 --learning-rate 1e-3 --json` CLI CUDA receipt (`backend: "cuda"`, `steps_completed: 50`, `loss_initial: 0.4521` -> `loss_final: 0.3604`, `frozen_base_bit_exact: true`, `elapsed_s: 0.2784`): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-cli-main-gx10-receipt.json` (`97e5499544a112ab50630dddd839e2069561ea3046bc01811bb69b3ed053ad07`)
- Live `unsloth 2026.3.17` (`matmul_lora` + `torch 2.11.0+cu130` + `bitsandbytes 0.49.2` NF4 + `AdamW8bit`) head-to-head on `gx10-a5b5` GB10 (identical `M=512, N=2048, K=2048, R=16, alpha=32.0, 50 steps`, 3x runs): `aprender` (`2056.68` median / `1992.35` min) achieves **`2.253x`** median speedup (`2.082x` strict min/max dominance) vs `unsloth` (`912.80` median / `956.91` max) and `1.174x` lower peak VRAM (`37.03 MB` vs `43.46 MB`); `lambda-labs` RTX 4090 recorded as `NOT_RUN` (`unsloth` not installed): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-unsloth-gx10.json` (`86fb968fba554b6a1865b72b61a7a2ce0812a352cec438afcf0929ad20b39eb4`)

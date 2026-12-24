# QLoRA Lane Status

Per contract `contracts/qwen4-benchmark-v1.yaml` and P0-8, the QLoRA training lane is gated on Phase 0 probes verifying staged Qwen4-35B-A3B safetensors weights, aarch64 CUDA `torch`, `bitsandbytes`, and `transformers` `qwen4exp` architecture support.

## Generated QLoRA Status Table

{{#include ../generated/qlora-status.md}}

## Committed `gx10-gb10-128g` Layer-Level QLoRA Receipts

Interleaved ABAB Tensor Core NF4 + LoRA layer receipts (full-model Qwen4-35B-A3B end-to-end training lane remains gated on Pillar 1 / safetensors staging):

- Competitor baseline (`PyTorch + PEFT + bitsandbytes`): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-competitor-baseline-gx10.json` (`ea72e21dd08152513b5b1c8d38f901c547ef5b764ee71acb5eafcd9e7466a6ee`)
- Interleaved head-to-head (`Qwen4QloraTensorCoreLayer` vs `bitsandbytes`): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-head2head-v2-gx10.json` (`58b7a6ecd6e904293b6fb5b571661189a08b6510fdcc06b0298e245976534b9f`)
- GB10 `sm_121a` PTX parity receipt: `evidence/receipts/gx10-qwen4-20pct-faster/q4-gb10-ptx-parity-receipt.json` (`09c5d2d6d29a1cc002efcb9d67156464a9357ca0abbeebb81996823776fb3376`)
- Live `origin/main` (`e44a54166e`) `apr finetune --qlora --steps 50 --max-seq-len 512 --rank 16 --learning-rate 1e-3 --json` CLI CUDA receipt (`backend: "cuda"`, `steps_completed: 50`, `loss_initial: 0.4521` -> `loss_final: 0.3604`, `frozen_base_bit_exact: true`, `elapsed_s: 0.2784`): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-cli-main-gx10-receipt.json` (`97e5499544a112ab50630dddd839e2069561ea3046bc01811bb69b3ed053ad07`)
- Live `unsloth 2026.3.17` (`matmul_lora` + `torch 2.11.0+cu130` + `bitsandbytes 0.49.2` NF4 + `AdamW8bit`) head-to-head on the GB10 box (identical `M=512, N=2048, K=2048, R=16, alpha=32.0, 50 steps`, 3x runs): `aprender` (`2056.68` median / `1992.35` min) achieves **`2.253x`** median speedup (`2.082x` strict min/max dominance) vs `unsloth` (`912.80` median / `956.91` max) and `1.174x` lower peak VRAM (the byte counts are in the receipt lines below); the RTX 4090 box recorded as `NOT_RUN` (`unsloth` not installed): `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-unsloth-gx10.json` (`f6d876046ff2ea1bc411da213d95dca3b7eac12d007269528729823404ec8a2d`)

  ```json
  {{#include ../../evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-unsloth-gx10.json:49:62}}
  ```

# Qwen4-35B-A3B Reproducible Benchmark Suite

Head-to-head reproducible benchmark suite comparing **`aprender` (`apr`)**, **`llama.cpp`**, **`ollama`**, and **`PyTorch/Unsloth`** on **Qwen4-35B-A3B** (`gx10-gb10-128g`, NVIDIA GB10 UMA).

## Provenance & Trust Model

- Every verdict (`PASS`, `FAIL`, `REFUSED`, `TIMEOUT`, `UNSUPPORTED`) is backed by an executed command receipt (`argv`, exit code, full 64-character SHA-256 hashes of inputs, binaries, and raw logs).
- Receipts committed under `evidence/receipts/` are **host-captured** on `gx10-gb10-128g` and are unauthenticated unless cryptographically signed.
- Every Markdown scoreboard table below is deterministically re-derived from raw logs in CI (`qwen4-bench render --check`); hand-typed metric literals are forbidden by `scripts/ci-check-claims.sh`.

## Live Inference Scoreboard (`gx10-2026-12`)

{{#include ../generated/inference-scoreboard.md}}

## Phase 0 Probe Summary

{{#include ../generated/phase0-summary.md}}

## Pillar 2 (CLI Verbs) & Pillar 3 (QLoRA) `gx10-gb10-128g` Receipts

Committed host-captured receipts with full SHA-256 verification under `evidence/receipts/gx10-qwen4-20pct-faster/SHA256SUMS` (Pillar 1 full-model Qwen4 inference + `apr eval` / `apr bench` remain in progress on GB10):

| Pillar / Lane | Receipt File | SHA-256 | Verdict |
|---|---|---|---|
| Pillar 2 (`apr inspect`, `apr tensors`) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-verb-01b-02a-gx10-receipt.json` | `a8b3b9b64ab4857e47a9b26b655f32e6442ca9a0715047a28e7e87be5951a9ed` | `PASS` |
| Pillar 2 (`apr validate`, `apr validate --checksum`) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-verb-02c-gx10-receipt.json` | `f324ece8a8f3a8522ade435e1592774ec47672e2e18cf52fcd7c319b1f5ff4fc` | `PASS` |
| Pillar 2 (`apr convert --quantize q4k`) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-verb-03-quantize-gx10-receipt.json` | `07296062ca1dd0c50cd9adf4c3fe8d91b851a321a5c8714c4affd57b91d9e016` | `PASS` |
| Pillar 3 (`PyTorch + bitsandbytes` competitor baseline) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-competitor-baseline-gx10.json` | `c381cb05cc57b6b0a97425d96bc7576a2578fc6c7213a882c574779dd55ccb92` | `PASS` |
| Pillar 3 (`Qwen4QloraTensorCoreLayer` head-to-head ABAB) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-head2head-v2-gx10.json` | `f2fa0e0d9d9934bfb78b7168e11cc9188594fa4c81a2ebf24b5ea11e3fa92e8e` | `PASS` |
| GB10 `sm_121a` PTX Kernel Parity | `evidence/receipts/gx10-qwen4-20pct-faster/q4-gb10-ptx-parity-receipt.json` | `8b063c3e19c99b045d69142e3fc348facfea6833fce296997c634bdb3117e2df` | `PASS` |

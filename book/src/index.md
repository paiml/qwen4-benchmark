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
| Pillar 2 (`apr inspect`, `apr tensors`) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-verb-01b-02a-gx10-receipt.json` | `efc054b0fdb11dacd1e0cd9390250837f114358ccdfe14e69b28562803695dbf` | `PASS` |
| Pillar 2 (`apr validate`, `apr validate --checksum`) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-verb-02c-gx10-receipt.json` | `3a768d01b31750b4788d343bb0f75908779d705f982bc750d57d55955922c2ff` | `PASS` |
| Pillar 2 (`apr convert --quantize q4k`) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-verb-03-quantize-gx10-receipt.json` | `38e74ea29fbe2d9eaa9047a64a4c62670d2d7552c8bf1fc8ee9dcbc7f017e92c` | `PASS` |
| Pillar 3 (`PyTorch + bitsandbytes` competitor baseline) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-competitor-baseline-gx10.json` | `ea72e21dd08152513b5b1c8d38f901c547ef5b764ee71acb5eafcd9e7466a6ee` | `PASS` |
| Pillar 3 (`Qwen4QloraTensorCoreLayer` head-to-head ABAB) | `evidence/receipts/gx10-qwen4-20pct-faster/q4-qlora-head2head-v2-gx10.json` | `58b7a6ecd6e904293b6fb5b571661189a08b6510fdcc06b0298e245976534b9f` | `PASS` |
| GB10 `sm_121a` PTX Kernel Parity | `evidence/receipts/gx10-qwen4-20pct-faster/q4-gb10-ptx-parity-receipt.json` | `09c5d2d6d29a1cc002efcb9d67156464a9357ca0abbeebb81996823776fb3376` | `PASS` |

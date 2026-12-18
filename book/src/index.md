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

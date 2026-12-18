# Qwen4-35B-A3B Reproducible Benchmark Suite

Head-to-head reproducible benchmark suite comparing **`aprender` (`apr`)**, **`llama.cpp`**, **`ollama`**, and **`PyTorch/Unsloth`** on **Qwen4-35B-A3B** (`gx10-gb10-128g`, NVIDIA GB10 UMA).

## Provenance & Trust Model

- Every verdict (`PASS`, `FAIL`, `REFUSED`, `TIMEOUT`, `UNSUPPORTED`) is backed by an executed command receipt (`argv`, exit code, full 64-character SHA-256 hashes of inputs/binaries/logs).
- Receipts committed under `evidence/receipts/` are **host-captured** on `gx10-gb10-128g` and are unauthenticated unless cryptographically signed.
- Every Markdown scoreboard table is deterministically re-derived from raw logs in CI (`qwen4-bench render --check`); hand-typed metric literals are forbidden by `scripts/ci-check-claims.sh`.

## Rollout Status

This repository is being constructed in six auditable PR waves (`Q4BM-001` through `Q4BM-006`):

1. **PR-1 (`Q4BM-001`)**: Repository scaffold, split CI/Pages workflows with SHA-pinned Actions, verified `mdbook`, and `bashrs`-clean receipt/claim gates.
2. **PR-2 (`Q4BM-002`)**: Phase 0 hardware and toolchain probes on `gx10-gb10-128g` (UMA memory calibration, `llama.cpp` build + diff hash, `ollama` private-server cgroup probe, `uv` aarch64 CUDA probe, `apr` refusal receipts).
3. **PR-3 (`Q4BM-003`)**: Frozen `contracts/qwen4-benchmark-v1.yaml` validated with `pv validate` and `pv lint`.
4. **PR-4 (`Q4BM-004`)**: Pure-Rust `qwen4-bench` CLI and library with full library line coverage and deterministic raw-log rendering.
5. **PR-5 (`Q4BM-005`)**: Interleaved inference benchmark runs on `gx10-gb10-128g`.
6. **PR-6 (`Q4BM-006`)**: QLoRA lane and auto-generated mdBook scoreboard published to GitHub Pages.

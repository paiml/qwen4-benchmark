# `paiml/qwen4-benchmark`

Reproducible head-to-head **Qwen4-35B-A3B** benchmark suite comparing **`aprender` (`apr`)**, **`llama.cpp`**, **`ollama`**, **`vLLM`**, **`vllm-oxide`/`cuda-oxide`**, and **`PyTorch/Unsloth`** on **NVIDIA GB10 UMA (`gx10-gb10-128g`)** and multi-hardware targets.

- **Live Scoreboard Book**: <https://paiml.github.io/qwen4-benchmark/>
- **Frozen Contract**: [`contracts/qwen4-benchmark-v1.yaml`](contracts/qwen4-benchmark-v1.yaml)
- **Generated Scoreboard Tables**: [`book/generated/inference-scoreboard.md`](book/generated/inference-scoreboard.md), [`book/generated/phase0-summary.md`](book/generated/phase0-summary.md), [`book/generated/qlora-status.md`](book/generated/qlora-status.md)
- **Live `gx10-gb10-128g` Pillar 1 (Inference), Pillar 2 (CLI Verbs) & Pillar 3 (QLoRA) Receipts**: [`evidence/receipts/gx10-qwen4-20pct-faster/SHA256SUMS`](evidence/receipts/gx10-qwen4-20pct-faster/SHA256SUMS) (full-model decode and prefill: `llama.cpp` measured, `apr` not measured on the released program; the `apr` ratios once here were calculated from kernel times, not run; `ollama 0.40.24` Linux CUDA `UNSUPPORTED_ON_LINUX_CUDA`, CLI verbs `apr inspect`/`tensors`/`validate`/`convert`, and QLoRA `1.668x` vs `PyTorch+bnb` / `2.253x` vs `unsloth 2026.3.17`).
- **Multi-Hardware Parity Receipts**: [`evidence/receipts/multi-hardware-parity/SHA256SUMS`](evidence/receipts/multi-hardware-parity/SHA256SUMS) (see [`book/src/multi-hardware.md`](book/src/multi-hardware.md) — NVIDIA RTX 4090 CUDA Graph, Hybrid GPU/CPU baselines, Apple M4 WGPU-Metal, AMD RDNA1 W5700X & RDNA3 RX 7700S laptop, ROCm `NOT_RUN`, and Intel Xeon AVX-512 `1.009x` vs `llama.cpp`).
- **Embedded WASM SIMD128 Qwen Receipts**: [`evidence/receipts/embedded-wasm-simd128/SHA256SUMS`](evidence/receipts/embedded-wasm-simd128/SHA256SUMS) (`Q4_0` `5.74x`, `Q4_K×Q8_K` `2.34x`–`2.71x`, `Q4_K×f32` `3.10x`, `Q5_K` `4.08x`, `Q6_K` `4.32x`, `Q8_0` LM head `6.96x`, Qwen4 GDN `4.25x`, Qwen4 HC `1.14x`, `Q8_K`/`Q8_0`/`bsums`/`RMSNorm` `2.13x`–`5.04x`, `RoPE`/`SwiGLU`/`Softmax` `2.75x`–`3.45x`, GQA KV-cache attention `c512` `3.35x` / `c2048` `2.91x` / `dot+axpy` `5.59x`, bookend `BF16` dot `49.37x` / `BF16->F32` `12.35x` / `F16->F32` `2.67x` / `argmax` `1.65x`, full token-in->token-out Qwen4 hybrid E2E decode `5.18x` on x86_64 and **`8.36x` on real ARM64 GB10 (Cortex-X925/A725 NEON)**; live Jetson `tegrastats` power telemetry is **LIVE CAPTURED** on Jetson Orin Nano Super (`2.90x` Qwen E2E / `3.09x` Qwen4 E2E energy efficiency gain via `scripts/run-jetson-wasm-power.sh`)).
- **Provenance Notice**: All receipts under `evidence/receipts/` are **host-captured** on `gx10-gb10-128g` (unauthenticated unless cryptographically signed). Every published metric table is deterministically re-derived from committed raw logs in CI via `qwen4-bench render --check`; zero hand-typed benchmark numbers are permitted in prose.

## Quality & Reproducibility Gates

- **Closed Verdict Enum**: `PASS | FAIL | REFUSED | TIMEOUT | UNSUPPORTED` — every non-`PASS` verdict requires an executed command receipt and blocker reference.
- **Full Integrity**: Every binary, model shard, and raw log is hashed with full 64-character SHA-256 digests verified by `scripts/ci-check-receipts.sh`.
- **Zero Hand-Typed Numbers**: Enforced by `scripts/ci-check-claims.sh` with a planted-failure `--self-test`.
- **Pure-Rust Harness**: `qwen4-bench` (`src/lib.rs` with full library line coverage enforced via `cargo llvm-cov --lib --fail-under-lines 100`, thin `src/main.rs`).
- **Privacy Hygiene**: the receipts check refuses home and mount paths, and the machine names it has a digest of, inside the files under `evidence/receipts/`. File and folder names are unchanged and some carry a machine word. The host key is `gx10-gb10-128g`.

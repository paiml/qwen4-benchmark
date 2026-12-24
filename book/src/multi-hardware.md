# Multi-Hardware Parity Matrix

This chapter aggregates live host-captured receipts across all hardware backends (`evidence/receipts/multi-hardware-parity/SHA256SUMS`, `evidence/receipts/gx10-qwen4-20pct-faster/SHA256SUMS`, and `evidence/receipts/embedded-wasm-simd128/SHA256SUMS`). Every cell is backed by a committed JSON receipt with full SHA-256 digest; unexecuted cells are explicitly marked `NOT_RUN` or `UNSUPPORTED_ON_LINUX_CUDA`.

## Cross-Hardware Head-to-Head Summary

Units: Decode / Prefill rates are in tokens per second (bare numbers); QLoRA rates are in optimizer steps per second; Speedup is ratio (`aprender` / competitor).

| Hardware Target | Backend | Model / Workload | Status | `aprender` Rate | `llama.cpp` Rate | `ollama` Rate | `vLLM` Rate | `vllm-oxide` / `cuda-oxide` | `unsloth` / `PyTorch` | Speedup | Receipt (`SHA-256`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **NVIDIA GB10 (`sm_121a`)** | `llama.cpp` only | `Qwen4-35B-A3B` `Q8_0` decode (`tg128`) | `NOT_RUN` | `NOT_RUN` | `55.96` | `UNSUPPORTED_ON_LINUX_CUDA` | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | N/A (inference) | `NOT_RUN` | `q4-inference-head2head-gx10.json` (`59c01185...`) |
| **NVIDIA GB10 (`sm_121a`)** | `llama.cpp` only | `Qwen4-35B-A3B` `UD-Q4_K_M` decode (`tg128`) | `NOT_RUN` | `NOT_RUN` | `57.77` | `UNSUPPORTED_ON_LINUX_CUDA` (`q4-ollama-probe-gx10.json`) | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | N/A (inference) | `NOT_RUN` | `q4-inference-head2head-gx10.json` (`59c01185...`) |
| **NVIDIA GB10 (`sm_121a`)** | `llama.cpp` only | `Qwen4-35B-A3B` Prefill (`pp512` / `pp2048` / `pp8192`) | `NOT_RUN` | `NOT_RUN` | `2,105.93`–`2,454.84` | `UNSUPPORTED_ON_LINUX_CUDA` | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | N/A (inference) | `NOT_RUN` | `q4-inference-head2head-gx10.json` (`59c01185...`) |
| **NVIDIA GB10 (`sm_121a`)** | CUDA NF4 Tensor Core QLoRA | `M=512, N=2048, K=2048, R=16` (50 steps) | `PASS` | `2,056.68` | N/A (training) | N/A (training) | N/A (training) | N/A (training) | `unsloth 2026.3.17`: `912.80` / `PyTorch+bnb`: `1,233.27` | **`2.253x`** vs `unsloth` / **`1.668x`** vs `PyTorch+bnb` | `q4-qlora-unsloth-gx10.json` (`4411aa94...`) & `q4-qlora-head2head-v2-gx10.json` (`58b7a6ec...`) |
| **NVIDIA RTX 4090 (`sm_89`)** | CUDA Graph (`619` kernels) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS` | `326.0` | `483.89` | `363.11` | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | `NOT_RUN` | `0.6737x` vs `llama.cpp` / `0.8978x` vs `ollama` (`cos=0.9999`) | `cuda-rtx4090.json` (`88f0abe5...`) |
| **Hybrid GPU/CPU (RTX 4090 box + RAM)** | Hybrid MoE offload (`MHW-HYBRID-03`) | `Qwen3.5-35B-A3B-UD-IQ4_XS` / `Qwen3-30B-A3B-Q4_K_M` | `NOT_RUN` | `NOT_RUN` | `ngl20: 8.95` (`ngl99: 202.48`) / `ngl24: 69.06` (`ngl99: 264.89`) | `NOT_RUN` | `NOT_RUN` (`vllm` not installed) | `NOT_RUN` (`vllm-oxide` not installed) | `NOT_RUN` | Pending `#9221` merge & live receipt | `hybrid-rtx4090.json` (`26ab4385...`) |
| **Multi-GPU (Single Host, Xeon box with 2x AMD W5700X)** | Multi-GPU tensor/pipeline sharding (`#9180`/`#9205`/`#9212`) | Qwen4 multi-GPU inference | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `UNSUPPORTED` (RDNA1 / no ROCm) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` | Sharding merged; live 2-GPU receipt pending `#9226` | Pending (`#9226`) |
| **Distributed GPU (Multi-Node, RTX 4090 box + GB10 box over 10G LAN)** | Multi-node distributed inference (`#9180`/`#9205`/`#9212`) | Qwen4 multi-node inference | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` (`vllm` not installed) | `NOT_RUN` (`vllm-oxide` not installed) | `NOT_RUN` | Sharding merged; live multi-node receipt pending `#9226` | Pending (`#9226`) |
| **Apple M4 (Unified)** | WGPU-Metal (F32 dequant baseline) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS` | `1.07` | `86.23` | `NOT_RUN` | `UNSUPPORTED` (no Metal/WGPU) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` (CUDA/ROCm only) | `0.0124x` (`cos=0.9999`, `32/32` match vs AMD W5700X) | `wgpu-apple-m4.json` (`47f0aa7d...`) |
| **AMD RDNA1 W5700X (`gfx1010`)** | Mesa RADV Vulkan WGPU (F32 baseline) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS` | `0.34` | `0.0` (not measured) | `33.53` | `UNSUPPORTED` (RDNA1 / WGPU) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` (ROCm absent) | `0.0101x` vs `ollama` (`cos=0.9999`, `16/16` match vs CPU) | `wgpu-amd-w5700x.json` (`49db34fe...`) |
| **AMD ROCm (W5700X / RX 7700S laptop)** | Native ROCm HIP (`libamdhip64`) | Qwen inference | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `UNSUPPORTED` (`libamdhip64` absent) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` | `libamdhip64` / `libhiprtc` absent | `rocm-not-run.json` (`ac31feea...`) |
| **AMD RDNA3 RX 7700S (laptop, NAVI33)** | Mesa RADV Vulkan WGPU (`wgpu-rdna3`) | `Qwen2.5-0.5B-Instruct-IQ4_XS.gguf` | `NOT_RUN` | `NOT_RUN` | `114.63` (Zen4 CPU `llama-bench`) | `NOT_RUN` | `NOT_RUN` (no ROCm/`vllm`) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` | Release `apr --features wgpu` build pending | `amd-rdna3-framework16.json` (`bb3ddabe...`) |
| **Intel Xeon W-3245 (AVX-512)** | CPU AVX-512 (`avx512f` + `avx512_vnni`) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS_BASELINE` | `7.9` | `7.83` | `NOT_RUN` | `NOT_RUN` (`vllm` not installed) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` (CPU out of scope) | **`1.009x`** vs `llama.cpp` | `intel-cpu-avx512.json` (`03d0e0f1...`) |
| **Jetson Orin Nano Super (`MAXN_SUPER`)** | Embedded WASM SIMD128 (`-Oz`) | Qwen & Qwen4 Hybrid E2E (`tegrastats` `VDD_IN`) | `PASS` | See [Embedded WASM](./embedded-wasm.md) | N/A (WASM) | N/A (WASM) | `UNSUPPORTED` (WASM) | `UNSUPPORTED` (WASM) | N/A (WASM) | **`3.199x`** Qwen / **`3.61x`** Qwen4 energy efficiency | `embedded-wasm-simd128/SHA256SUMS` |

**`apr` on this model: not measured on the released program.** The `apr` figures that stood here were calculated from kernel times, the decode ones also from an acceptance rate assumed from five drafted tokens; no full run of the model stood behind them. Hand measurements of builds newer than `0.82.0` are recorded in [aprender#9707](https://github.com/paiml/aprender/issues/9707) and [aprender#9631](https://github.com/paiml/aprender/issues/9631).

## Committed Multi-Hardware Parity Manifest

Full SHA-256 digests are stored in `evidence/receipts/multi-hardware-parity/SHA256SUMS` and verified by `scripts/ci-check-receipts.sh`:

- `cuda-rtx4090.json`: `88f0abe5dcf56d6bf4f55b0a5df3a8f4d29753b931a1d54d7b03221c1063f3dd`
- `intel-cpu-avx512.json`: `03d0e0f1ff8d4818f872363fd39012174d53fa90f4496057dde5ed045742c780`
- `wgpu-amd-w5700x.json`: `49db34fe2ea1a0fc1aa491a51b3500287e751549492b9d04d3177ff6c24ebe47`
- `rocm-not-run.json`: `ac31feeabc58c9d48e6e78bb82578ce21ac4330e5a80aea2e1c3369eff43c1f3`
- `wgpu-apple-m4.json`: `47f0aa7db93f055d99ff7cf3d7ce8c854f33581d24f248e25123f7288d4f5059`
- `hybrid-rtx4090.json`: `26ab438581b16ad2146b47a0071fd491de3ca56094ba39302ea31a0bf4c196ac`
- `vllm-probe.json`: `7153a43a72c22c6f40e9346e73c206a2a48ff82f4fef3d92c1fbd56995c32223`
- `amd-rdna3-framework16.json`: `bb3ddabed5a7356fef68746127d59a6e0c65aa8d17154a31b728091c7f74426b`
- `vllm-oxide-probe.json`: `a3efc1229f9a912b9a16ab59804fb064f04faebab76bf3d4c8631a3fc40f3e8a`

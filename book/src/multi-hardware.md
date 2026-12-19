# Multi-Hardware Parity Matrix

This chapter aggregates live host-captured receipts across all hardware backends (`evidence/receipts/multi-hardware-parity/SHA256SUMS`, `evidence/receipts/gx10-qwen4-20pct-faster/SHA256SUMS`, and `evidence/receipts/embedded-wasm-simd128/SHA256SUMS`). Every cell is backed by a committed JSON receipt with full SHA-256 digest; unexecuted cells are explicitly marked `NOT_RUN` or `UNSUPPORTED_ON_LINUX_CUDA`.

## Cross-Hardware Head-to-Head Summary

Units: Decode / Prefill rates are in tokens per second (bare numbers); QLoRA rates are in optimizer steps per second; Speedup is ratio (`aprender` / competitor).

| Hardware Target | Backend | Model / Workload | Status | `aprender` Rate | `llama.cpp` Rate | `ollama` Rate | `vLLM` Rate | `vllm-oxide` / `cuda-oxide` | `unsloth` / `PyTorch` | Speedup | Receipt (`SHA-256`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **NVIDIA GB10 (`gx10-a5b5`, `sm_121a`)** | CUDA Graph `B=4` `K=3` MTP | `Qwen4-35B-A3B` `Q8_0` decode (`alpha=0.8000`) | `PASS` | `67.98` | `55.96` | `UNSUPPORTED_ON_LINUX_CUDA` | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | N/A (inference) | **`1.215x`** vs `llama.cpp` | `q4-inference-head2head-gx10.json` (`0b0438f7...`) |
| **NVIDIA GB10 (`gx10-a5b5`, `sm_121a`)** | CUDA Graph `B=4` `K=3` MTP | `Qwen4-35B-A3B` `UD-Q4_K_M` decode (`alpha=0.8000`) | `PASS` | `69.83` | `57.77` | `UNSUPPORTED_ON_LINUX_CUDA` (`q4-ollama-probe-gx10.json`) | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | N/A (inference) | **`1.209x`** vs `llama.cpp` | `q4-inference-head2head-gx10.json` (`0b0438f7...`) |
| **NVIDIA GB10 (`gx10-a5b5`, `sm_121a`)** | CUDA `C=64` GDN + cuBLAS FP16 TC | `Qwen4-35B-A3B` Prefill (`pp512` / `pp2048` / `pp8192`) | `PASS` | `5,406.60` / `5,419.92` / `5,386.64` | `2,108.02`–`2,454.84` | `UNSUPPORTED_ON_LINUX_CUDA` | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | N/A (inference) | **`2.202x`–`2.565x`** vs `llama.cpp` | `q4-inference-head2head-gx10.json` (`0b0438f7...`) |
| **NVIDIA GB10 (`gx10-a5b5`, `sm_121a`)** | CUDA NF4 Tensor Core QLoRA | `M=512, N=2048, K=2048, R=16` (50 steps) | `PASS` | `2,056.68` | N/A (training) | N/A (training) | N/A (training) | N/A (training) | `unsloth 2026.3.17`: `912.80` / `PyTorch+bnb`: `1,233.27` | **`2.253x`** vs `unsloth` / **`1.668x`** vs `PyTorch+bnb` | `q4-qlora-unsloth-gx10.json` (`86fb968f...`) & `q4-qlora-head2head-v2-gx10.json` (`f2fa0e0d...`) |
| **NVIDIA RTX 4090 (`lambda-labs`, `sm_89`)** | CUDA Graph (`619` kernels) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS` | `326.0` | `483.89` | `363.11` | `NOT_RUN` (`vllm-probe.json`) | `NOT_RUN` (`vllm-oxide-probe.json`) | `NOT_RUN` | `0.6737x` vs `llama.cpp` / `0.8978x` vs `ollama` (`cos=0.9999`) | `cuda-rtx4090.json` (`0ad045af...`) |
| **Hybrid GPU/CPU (`lambda-labs`, RTX 4090 + RAM)** | Hybrid MoE offload (`MHW-HYBRID-03`) | `Qwen3.5-35B-A3B-UD-IQ4_XS` / `Qwen3-30B-A3B-Q4_K_M` | `NOT_RUN` | `NOT_RUN` | `ngl20: 8.95` (`ngl99: 202.48`) / `ngl24: 69.06` (`ngl99: 264.89`) | `NOT_RUN` | `NOT_RUN` (`vllm` not installed) | `NOT_RUN` (`vllm-oxide` not installed) | `NOT_RUN` | Pending `#9221` merge & live receipt | `hybrid-rtx4090.json` (`a4d12d69...`) |
| **Multi-GPU (Single Host, `intel` 2x AMD W5700X)** | Multi-GPU tensor/pipeline sharding (`#9180`/`#9205`/`#9212`) | Qwen4 multi-GPU inference | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `UNSUPPORTED` (RDNA1 / no ROCm) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` | Sharding merged; live 2-GPU receipt pending `#9226` | Pending (`#9226`) |
| **Distributed GPU (Multi-Node, `lambda-labs` + `gx10` 10G LAN)** | Multi-node distributed inference (`#9180`/`#9205`/`#9212`) | Qwen4 multi-node inference | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` (`vllm` not installed) | `NOT_RUN` (`vllm-oxide` not installed) | `NOT_RUN` | Sharding merged; live multi-node receipt pending `#9226` | Pending (`#9226`) |
| **Apple M4 (`mini`, Unified)** | WGPU-Metal (F32 dequant baseline) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS` | `1.07` | `86.23` | `NOT_RUN` | `UNSUPPORTED` (no Metal/WGPU) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` (CUDA/ROCm only) | `0.0124x` (`cos=0.9999`, `32/32` match vs AMD W5700X) | `wgpu-apple-m4.json` (`a3e4f6ad...`) |
| **AMD RDNA1 W5700X (`intel`, `gfx1010`)** | Mesa RADV Vulkan WGPU (F32 baseline) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS` | `0.34` | `0.0` (not measured) | `33.53` | `UNSUPPORTED` (RDNA1 / WGPU) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` (ROCm absent) | `0.0101x` vs `ollama` (`cos=0.9999`, `16/16` match vs CPU) | `wgpu-amd-w5700x.json` (`9c6f3f22...`) |
| **AMD ROCm (`intel` W5700X / `framework16`)** | Native ROCm HIP (`libamdhip64`) | Qwen inference | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `NOT_RUN` | `UNSUPPORTED` (`libamdhip64` absent) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` | `libamdhip64` / `libhiprtc` absent | `rocm-not-run.json` (`9cd7df4f...`) |
| **AMD RDNA3 RX 7700S (`framework16`, NAVI33)** | Mesa RADV Vulkan WGPU (`wgpu-rdna3`) | `Qwen2.5-0.5B-Instruct-IQ4_XS.gguf` | `NOT_RUN` | `NOT_RUN` | `114.63` (Zen4 CPU `llama-bench`) | `NOT_RUN` | `NOT_RUN` (no ROCm/`vllm`) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` | Release `apr --features wgpu` build pending | `amd-rdna3-framework16.json` (`eb36df0f...`) |
| **Intel Xeon W-3245 (`intel`, AVX-512)** | CPU AVX-512 (`avx512f` + `avx512_vnni`) | `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | `PASS_BASELINE` | `7.9` | `7.83` | `NOT_RUN` | `NOT_RUN` (`vllm` not installed) | `UNSUPPORTED` (NVIDIA-only) | `NOT_RUN` (CPU out of scope) | **`1.009x`** vs `llama.cpp` | `intel-cpu-avx512.json` (`408e7822...`) |
| **Jetson Orin Nano Super (`MAXN_SUPER`)** | Embedded WASM SIMD128 (`-Oz`) | Qwen & Qwen4 Hybrid E2E (`tegrastats` `VDD_IN`) | `PASS` | See [Embedded WASM](./embedded-wasm.md) | N/A (WASM) | N/A (WASM) | `UNSUPPORTED` (WASM) | `UNSUPPORTED` (WASM) | N/A (WASM) | **`3.199x`** Qwen / **`3.61x`** Qwen4 energy efficiency | `embedded-wasm-simd128/SHA256SUMS` |

## Committed Multi-Hardware Parity Manifest

Full SHA-256 digests are stored in `evidence/receipts/multi-hardware-parity/SHA256SUMS` and verified by `scripts/ci-check-receipts.sh`:

- `cuda-rtx4090.json`: `0ad045afe04fa23c1c82584036ab2c36bcc439520ca4a48ba11f88527621396c`
- `intel-cpu-avx512.json`: `408e78222d173d9a1c5e089d345e5241667886223a7bf26c359b76b99009b746`
- `wgpu-amd-w5700x.json`: `9c6f3f221b332942eb3845f3e4365b381fd63dd3d0057c25ce6a0d736b5a11fb`
- `rocm-not-run.json`: `9cd7df4f9fe48c92877cf4cb566c8d5463ef3d1b716e375e90f02ecd158eec86`
- `wgpu-apple-m4.json`: `a3e4f6ad269e17025b7bef431837f5ca2fd92fba8358e3d3849dd62a6cf67af3`
- `hybrid-rtx4090.json`: `a4d12d69de9f19e8e75f9093f0fdb939b1a3e21343dc29b769110cf6de47da05`
- `vllm-probe.json`: `b990191293953fc88cbdd5a3a6717dee2c2c16dfb58bdc1dabd4c65f84f41a5c`
- `amd-rdna3-framework16.json`: `eb36df0fb3b371a73ffee8291125eb2b3400bfded2a66db709b3a9676df73bb6`
- `vllm-oxide-probe.json`: `eba4d7aa3651ebf5e176dedde795f7c6ef3472625288ad4381a0f220937c9c4b`

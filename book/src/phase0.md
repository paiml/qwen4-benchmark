# Phase 0 Hardware & Toolchain Probes

Before freezing `contracts/qwen4-benchmark-v1.yaml`, five empirical probes were executed on `gx10-gb10-128g` (NVIDIA GB10 UMA, Driver 590.48.01, CUDA 13.3):

1. **UMA CUDA Memory Calibration**: Proved that `cudaMalloc` allocations on GB10 UMA bypass `memcg memory.peak` and `/proc/<pid>/smaps_rollup`, while `nvidia-smi --query-compute-apps` and `/proc/meminfo MemAvailable` observe them accurately.
2. **`llama.cpp` Build & Model Integrity**: Built `llama-server`, `llama-bench`, `llama-perplexity`, and `llama-gguf-split` from clean `llama.cpp@0a59041a37` (`GGML_CUDA=ON`, `sm_121a-real`) and recorded full 64-character SHA-256 digests of all binaries and 2-shard GGUF files (`UD-Q4_K_M` and `Q8_0`).
3. **`ollama` 2-Shard & Private Cgroup Probe**: Imported 2-shard `UD-Q4_K_M` inside a private `systemd-run --user --scope` cgroup; inference fails with `UNSUPPORTED` (`unknown pre-tokenizer type: 'qwen4'`).
4. **QLoRA / `uv` / Safetensors Probe**: Recorded executed `UNSUPPORTED` verdict (no Qwen4-35B-A3B safetensors staged on host).
5. **`apr 0.80.0` Refusal Probes**: Recorded executed `REFUSED` and `TIMEOUT` receipts citing `#8079`, `#9099`, and `#9100`.

## Generated Phase 0 Summary

{{#include ../generated/phase0-summary.md}}

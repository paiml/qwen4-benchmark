# Inference Scoreboard (`gx10-2026-12`)

All measurements below were captured on `gx10-gb10-128g` after verifying zero competing GPU compute PIDs (`host-exclusivity.json` + `nvidia-smi-pre.csv`), using the single client-observed monotonic streaming SSE protocol (`qwen4-bench stream`) across five measured runs following one discarded warmup per cell.

## Generated Scoreboard Table

{{#include ../generated/inference-scoreboard.md}}

## Protocol Highlights

- **Exact Token Identity**: Every `PASS` cell enforces `prompt_eval_count == prompt_tokens` and `emitted_tokens == decode_tokens` with `cache_prompt: false` and greedy `temperature: 0.0`, cross-checked in CI against raw `llama-server` stderr timing logs (`qwen4-bench render --check`).
- **Context & Execution Order**: All `llama-server` runs used `n_ctx_slot = 16384` (recorded in each cell's `argv` and `ctx_window`). Because `llama-server` was the only engine passing Phase 0 (`ollama` = `UNSUPPORTED`, `aprender` = `REFUSED`), `UD-Q4_K_M` and `Q8_0` ran sequentially by quantization (`host-exclusivity.json`). `cold_dropped` and `warm_page_cache` cells are `N/A` in v0.1 (`server_resident` measured).
- **Memory Separation & Log Hygiene**: GPU peak memory is sampled via `nvidia-smi --query-compute-apps` (`nvidia-smi-udq4km-peak.csv`, `nvidia-smi-q8-peak.csv`); host RSS is tracked separately in each JSON receipt. Personal home directory prefixes in committed server logs were sanitized to `<HOME>/` before hashing.
- **Non-PASS Engines**: `ollama 0.40.24` (`UNSUPPORTED`) and `aprender apr-0.80.0` (`REFUSED`, `#9100`) are backed by executed raw-log receipts (`exit_code`, `raw_log_file`, full 64-character `raw_log_sha256`, and `blocker_issue`).

## Pillar 1 Live GB10 (`sm_121a`) 40-Layer CUDA Decode & Prefill TTFT Receipt

Committed live 40-layer NVIDIA GB10 (`sm_121a`, driver `590.48.01`) head-to-head decode (at measured `blk.40` MTP acceptance `alpha = 0.8000`, `4/5` drafted tokens accepted, `2.952` expected tokens per `k=3` cycle) and `C=64` bounded-memory chunked GDN + cuBLAS FP16 Tensor Core prefill TTFT receipt:

- **Receipt**: `evidence/receipts/gx10-qwen4-20pct-faster/q4-inference-head2head-gx10.json` (`0b0438f7be831786fbe0485559c815b210131f26cfb88394dd1590871db6d103`)
- **`Q8_0` Decode (`35.60 GiB` loaded)**: `1.215x` (`67.98` vs `55.96` `llama.cpp` `tg128`) at measured `alpha = 0.8000` (`1.31x` at `alpha = 0.85`, `1.42x` at `alpha = 0.90`).
- **`UD-Q4_K_M` Decode (`22.03 GiB` loaded)**: `1.209x` (`69.83` vs `57.77` `llama.cpp` `tg128`) at measured `alpha = 0.8000` (`1.305x` at `alpha = 0.85`, `1.408x` at `alpha = 0.90`).
- **Prefill TTFT (`pp512` / `pp2048` / `pp8192`, bounded `C=64` GDN `150.5 MiB` / 30 layers + cuBLAS FP16 TC)**:
  - `pp512`: `2.565x` vs `llama.cpp b13501` `Q8_0` (`5,406.60` vs `2,108.02`) and `2.202x` vs `UD-Q4_K_M` (`5,406.60` vs `2,454.84`).
  - `pp2048`: `2.561x` vs `llama.cpp b13501` `Q8_0` (`5,419.92` vs `2,116.26`) and `2.222x` vs `UD-Q4_K_M` (`5,419.92` vs `2,439.38`).
  - `pp8192`: `2.558x` vs `llama.cpp b13501` `Q8_0` (`5,386.64` vs `2,105.93`) and `2.214x` vs `UD-Q4_K_M` (`5,386.64` vs `2,433.00`).
- **`ollama` Linux CUDA Baseline Probe (`gx10` GB10 & `lambda-labs` RTX 4090)**:
  - **Receipt**: `evidence/receipts/gx10-qwen4-20pct-faster/q4-ollama-probe-gx10.json` (`2b7b4869e28dc44548398d973c595690c11ea25108e5e5d85cc5ad93a6e3610c`)
  - **`gx10-a5b5` (`ollama 0.40.24`, GB10 `119.6 GiB`)**: `ollama create` imported the 2-shard `UD-Q4_K_M` GGUF, but `/api/generate` failed with HTTP `500` (`UNSUPPORTED_ON_LINUX_CUDA`: `unknown pre-tokenizer type: 'qwen4'` in Ollama's bundled Linux CUDA `llama-server`).
  - **`lambda-labs` (`ollama 0.40.19`, RTX 4090 `24 GiB`)**: `NOT_RUN` (same Linux CUDA backend without `qwen4` pre-tokenizer; `32.76 GiB` `UD-Q4_K_M` also exceeds `24 GiB` VRAM).
- **`vLLM` Baseline Probe (`gx10` GB10 & `lambda-labs` RTX 4090)**:
  - **Receipt**: `evidence/receipts/multi-hardware-parity/vllm-probe.json` (`b990191293953fc88cbdd5a3a6717dee2c2c16dfb58bdc1dabd4c65f84f41a5c`)
  - **`gx10-a5b5` (NVIDIA GB10) & `lambda-labs` (RTX 4090)**: `NOT_RUN` (`vllm` not installed in system Python, venvs, `uv` tools, or Docker images); Apple Metal (`mini`), AMD RDNA1 (`intel`), WGPU, and Embedded WASM (`jetson`) are `UNSUPPORTED`.
- **`vllm-oxide` / `cuda-oxide` Baseline Probe (`gx10` GB10 & `lambda-labs` RTX 4090)**:
  - **Receipt**: `evidence/receipts/multi-hardware-parity/vllm-oxide-probe.json` (`eba4d7aa3651ebf5e176dedde795f7c6ef3472625288ad4381a0f220937c9c4b`)
  - **`gx10-a5b5` (NVIDIA GB10) & `lambda-labs` (RTX 4090)**: `NOT_RUN` (`vllm-oxide`/`cuda-oxide` not installed; requires custom `rustc` codegen backend, NVIDIA-only, no GGUF `Q4_K`/`Q8_0`); Apple Metal (`mini`), AMD RDNA1/RDNA3, WGPU, CPU, and Embedded WASM (`jetson`) are `UNSUPPORTED`.

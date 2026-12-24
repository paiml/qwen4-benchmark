# Inference Scoreboard (`gx10-2026-12`)

All measurements below were captured on `gx10-gb10-128g` after verifying zero competing GPU compute PIDs (`host-exclusivity.json` + `nvidia-smi-pre.csv`), using the single client-observed monotonic streaming SSE protocol (`qwen4-bench stream`) across five measured runs following one discarded warmup per cell.

## Generated Scoreboard Table

{{#include ../generated/inference-scoreboard.md}}

## Protocol Highlights

- **Exact Token Identity**: Every `PASS` cell enforces `prompt_eval_count == prompt_tokens` and `emitted_tokens == decode_tokens` with `cache_prompt: false` and greedy `temperature: 0.0`, cross-checked in CI against raw `llama-server` stderr timing logs (`qwen4-bench render --check`).
- **Context & Execution Order**: All `llama-server` runs used `n_ctx_slot = 16384` (recorded in each cell's `argv` and `ctx_window`). Because `llama-server` was the only engine passing Phase 0 (`ollama` = `UNSUPPORTED`, `aprender` = `REFUSED`), `UD-Q4_K_M` and `Q8_0` ran sequentially by quantization (`host-exclusivity.json`). `cold_dropped` and `warm_page_cache` cells are `N/A` in v0.1 (`server_resident` measured).
- **Memory Separation & Log Hygiene**: GPU peak memory is sampled via `nvidia-smi --query-compute-apps` (`nvidia-smi-udq4km-peak.csv`, `nvidia-smi-q8-peak.csv`); host RSS is tracked separately in each JSON receipt. Personal home directory prefixes in committed server logs were sanitized to `<HOME>/` before hashing.
- **Non-PASS Engines**: `ollama 0.40.24` (`UNSUPPORTED`) and `aprender apr-0.80.0` (`REFUSED`, `#9100`) are backed by executed raw-log receipts (`exit_code`, `raw_log_file`, full 64-character `raw_log_sha256`, and `blocker_issue`).

## Pillar 1 on the GB10 box (`sm_121a`): what was measured

Full-model decode and prefill on the GB10 box (driver `590.48.01`) were measured for `llama.cpp` only:

- **Receipt**: `evidence/receipts/gx10-qwen4-20pct-faster/q4-inference-head2head-gx10.json` (`59c01185312f765c311b806cadff5ee8454b35023ea0184ea5af7bde98614673`)
- **Decode, `llama.cpp` `tg128` (`llama.cpp` only)**: `55.96` with `Q8_0`, `57.77` with `UD-Q4_K_M`.
- **Prefill, `llama.cpp b13501` (`llama.cpp` only)**, `Q8_0` / `UD-Q4_K_M`: `pp512` `2,108.02` / `2,454.84`, `pp2048` `2,116.26` / `2,439.38`, `pp8192` `2,105.93` / `2,433.00`.

**`apr` on this model: not measured on the released program.** The `apr` figures that stood here were calculated from kernel times, the decode ones also from an acceptance rate assumed from five drafted tokens; no full run of the model stood behind them. Hand measurements of builds newer than `0.82.0` are recorded in [aprender#9707](https://github.com/paiml/aprender/issues/9707) and [aprender#9631](https://github.com/paiml/aprender/issues/9631).

- **`ollama` Linux CUDA Baseline Probe (GB10 box and RTX 4090 box)**:
  - **Receipt**: `evidence/receipts/gx10-qwen4-20pct-faster/q4-ollama-probe-gx10.json` (`f8cf61f7559bfa6fdf34980a00c96728a1d27481b47771a806da0cd0749f7be9`)
  - **GB10 box (`ollama 0.40.24`)**: `ollama create` imported the 2-shard `UD-Q4_K_M` GGUF, but `/api/generate` failed with HTTP `500` (`UNSUPPORTED_ON_LINUX_CUDA`: `unknown pre-tokenizer type: 'qwen4'` in Ollama's bundled Linux CUDA `llama-server`).
  - **RTX 4090 box (`ollama 0.40.19`)**: `NOT_RUN` (same Linux CUDA backend without `qwen4` pre-tokenizer; the `UD-Q4_K_M` model file is also larger than the card's memory).

The sizes, as the `ollama` probe receipt gives them:

```json
{{#include ../../evidence/receipts/gx10-qwen4-20pct-faster/q4-ollama-probe-gx10.json:6:8}}
{{#include ../../evidence/receipts/gx10-qwen4-20pct-faster/q4-ollama-probe-gx10.json:17:19}}
```

- **`vLLM` Baseline Probe (GB10 box and RTX 4090 box)**:
  - **Receipt**: `evidence/receipts/multi-hardware-parity/vllm-probe.json` (`b196c0280f745557ab77aa3cd95770d4ab08a4a5756f810163b247cc73bab264`)
  - **GB10 box and RTX 4090 box**: `NOT_RUN` (`vllm` not installed in system Python, venvs, `uv` tools, or Docker images); Apple Metal, AMD RDNA1, WGPU, and Embedded WASM (Jetson) are `UNSUPPORTED`.
- **`vllm-oxide` / `cuda-oxide` Baseline Probe (GB10 box and RTX 4090 box)**:
  - **Receipt**: `evidence/receipts/multi-hardware-parity/vllm-oxide-probe.json` (`14be0f2b0e522ac343181ccba58bb50847c58cc79f3ee5d747e24a256f756355`)
  - **GB10 box and RTX 4090 box**: `NOT_RUN` (`vllm-oxide`/`cuda-oxide` not installed; requires custom `rustc` codegen backend, NVIDIA-only, no GGUF `Q4_K`/`Q8_0`); Apple Metal, AMD RDNA1/RDNA3, WGPU, CPU, and Embedded WASM (Jetson) are `UNSUPPORTED`.

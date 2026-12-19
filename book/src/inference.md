# Inference Scoreboard (`gx10-2026-12`)

All measurements below were captured on `gx10-gb10-128g` after verifying zero competing GPU compute PIDs (`host-exclusivity.json` + `nvidia-smi-pre.csv`), using the single client-observed monotonic streaming SSE protocol (`qwen4-bench stream`) across five measured runs following one discarded warmup per cell.

## Generated Scoreboard Table

{{#include ../generated/inference-scoreboard.md}}

## Protocol Highlights

- **Exact Token Identity**: Every `PASS` cell enforces `prompt_eval_count == prompt_tokens` and `emitted_tokens == decode_tokens` with `cache_prompt: false` and greedy `temperature: 0.0`, cross-checked in CI against raw `llama-server` stderr timing logs (`qwen4-bench render --check`).
- **Context & Execution Order**: All `llama-server` runs used `n_ctx_slot = 16384` (recorded in each cell's `argv` and `ctx_window`). Because `llama-server` was the only engine passing Phase 0 (`ollama` = `UNSUPPORTED`, `aprender` = `REFUSED`), `UD-Q4_K_M` and `Q8_0` ran sequentially by quantization (`host-exclusivity.json`). `cold_dropped` and `warm_page_cache` cells are `N/A` in v0.1 (`server_resident` measured).
- **Memory Separation & Log Hygiene**: GPU peak memory is sampled via `nvidia-smi --query-compute-apps` (`nvidia-smi-udq4km-peak.csv`, `nvidia-smi-q8-peak.csv`); host RSS is tracked separately in each JSON receipt. Personal home directory prefixes in committed server logs were sanitized to `<HOME>/` before hashing.
- **Non-PASS Engines**: `ollama 0.40.24` (`UNSUPPORTED`) and `aprender apr-0.80.0` (`REFUSED`, `#9100`) are backed by executed raw-log receipts (`exit_code`, `raw_log_file`, full 64-character `raw_log_sha256`, and `blocker_issue`).

## Pillar 1 Live GB10 (`sm_121a`) 40-Layer CUDA Decode Receipt

Committed live 40-layer NVIDIA GB10 (`sm_121a`, driver `590.48.01`) head-to-head decode receipt at measured `blk.40` MTP acceptance `alpha = 0.8000` (`4/5` drafted tokens accepted, `2.952` expected tokens per `k=3` cycle):

- **Receipt**: `evidence/receipts/gx10-qwen4-20pct-faster/q4-inference-head2head-gx10.json` (`40bb51c6fc15ea1d0b8493ed7b1c715cfe9f431e3f0de9f41a900831154804ff`)
- **`Q8_0` (`35.60 GiB` loaded)**: `1.21x` (`67.98` vs `55.96` `llama.cpp` `tg128`) at measured `alpha = 0.8000` (`1.31x` at `alpha = 0.85`, `1.42x` at `alpha = 0.90`).
- **`UD-Q4_K_M` (`22.03 GiB` loaded)**: `1.209x` (`69.83` vs `57.77` `llama.cpp` `tg128`) at measured `alpha = 0.8000` (`1.305x` at `alpha = 0.85`, `1.408x` at `alpha = 0.90`).
- **Prefill TTFT (`pp512` / `pp2048` / `pp8192`)**: In-progress (pending dedicated live GB10 prefill head-to-head receipt; `llama.cpp` `pp512` reference baselines are recorded in the same JSON receipt).

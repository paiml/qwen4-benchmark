# Inference Scoreboard (`gx10-2026-12`)

All measurements below were captured on `gx10-gb10-128g` after verifying zero competing GPU compute PIDs (`host-exclusivity.json` + `nvidia-smi-pre.csv`), using the single client-observed monotonic streaming SSE protocol (`qwen4-bench stream`) across five measured runs following one discarded warmup per cell.

## Generated Scoreboard Table

{{#include ../generated/inference-scoreboard.md}}

## Protocol Highlights

- **Exact Token Identity**: Every `PASS` cell enforces `prompt_eval_count == prompt_tokens` and `emitted_tokens == decode_tokens` with `cache_prompt: false` and greedy `temperature: 0.0`, cross-checked in CI against raw `llama-server` stderr timing logs (`qwen4-bench render --check`).
- **Context & Execution Order**: All `llama-server` runs used `n_ctx_slot = 16384` (recorded in each cell's `argv` and `ctx_window`). Because `llama-server` was the only engine passing Phase 0 (`ollama` = `UNSUPPORTED`, `aprender` = `REFUSED`), `UD-Q4_K_M` and `Q8_0` ran sequentially by quantization (`host-exclusivity.json`). `cold_dropped` and `warm_page_cache` cells are `N/A` in v0.1 (`server_resident` measured).
- **Memory Separation & Log Hygiene**: GPU peak memory is sampled via `nvidia-smi --query-compute-apps` (`nvidia-smi-udq4km-peak.csv`, `nvidia-smi-q8-peak.csv`); host RSS is tracked separately in each JSON receipt. Personal home directory prefixes in committed server logs were sanitized to `<HOME>/` before hashing.
- **Non-PASS Engines**: `ollama 0.40.24` (`UNSUPPORTED`) and `aprender apr-0.80.0` (`REFUSED`, `#9100`) are backed by executed raw-log receipts (`exit_code`, `raw_log_file`, full 64-character `raw_log_sha256`, and `blocker_issue`).

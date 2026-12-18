# Methodology & Contract

The benchmark methodology is formally frozen in `contracts/qwen4-benchmark-v1.yaml` and validated locally with `pv validate` and `pv lint` (with all five falsification tests bound to unit tests in `src/lib.rs`). GitHub Actions CI enforces `shell-and-receipts`, `rust-harness` (format, clippy, unit tests, full library line coverage, `cargo deny`, and `qwen4-bench render --check`), and `book-build` under a fail-closed `gate` job.

## Core Invariants

- **Closed Verdict Enum**: `PASS | FAIL | REFUSED | TIMEOUT | UNSUPPORTED`. Every cell verdict is re-derived from raw receipts in `qwen4-bench render --check`; non-`PASS` cells must carry `exit_code`, `raw_log_file`, matching 64-character `raw_log_sha256`, and `blocker_issue`.
- **Three Explicit Cache States**: `cold_dropped`, `warm_page_cache`, and `server_resident` (`cold_dropped` and `warm_page_cache` are `N/A` in v0.1).
- **Single Client-Observed Protocol**: Monotonic client clock measures TTFT (first non-empty content token) and decode throughput across all HTTP-streaming engines, cross-checked against raw server timing logs.
- **Zero Hand-Typed Numbers**: `scripts/ci-check-claims.sh` rejects numeric metric literals in `README.md` and `book/src/` and validates `book/generated/` headers, while `qwen4-bench render --check` verifies exact byte-for-byte derivation from committed raw receipts.
- **Privacy Hygiene**: Personal filesystem paths are stripped to `<HOME>/` before hashing and verified across all receipt files by `scripts/ci-check-receipts.sh`.

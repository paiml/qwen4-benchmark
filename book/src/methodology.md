# Methodology & Contract

The benchmark methodology is formally frozen in `contracts/qwen4-benchmark-v1.yaml` and validated by `pv validate` and `pv lint` (with all five falsification tests bound to unit tests in `src/lib.rs`).

## Core Invariants

- **Closed Verdict Enum**: `PASS | FAIL | REFUSED | TIMEOUT | UNSUPPORTED`. No vacuous `NOT_RUN` placeholders are permitted.
- **Three Explicit Cache States**: `cold_dropped`, `warm_page_cache`, and `server_resident`.
- **Single Client-Observed Protocol**: Monotonic client clock measures TTFT (first non-empty content token) and decode throughput across all HTTP-streaming engines.
- **Zero Hand-Typed Numbers**: `scripts/ci-check-claims.sh` rejects numeric metric literals in `README.md` and `book/src/`, while `qwen4-bench render --check` verifies exact byte-for-byte derivation from committed raw receipts.
- **Privacy Hygiene**: Personal filesystem paths are stripped from all public receipts (`scripts/ci-check-receipts.sh`).

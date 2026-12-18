# `paiml/qwen4-benchmark`

Reproducible head-to-head **Qwen4-35B-A3B** benchmark suite comparing **`aprender` (`apr`)**, **`llama.cpp`**, **`ollama`**, and **`PyTorch/Unsloth`** on **NVIDIA GB10 UMA (`gx10-gb10-128g`)**.

- **Live Scoreboard Book**: <https://paiml.github.io/qwen4-benchmark/>
- **Provenance Notice**: All receipts under `evidence/receipts/` are **host-captured** (unauthenticated unless signed). Every published metric table is deterministically re-derived from committed raw logs in CI; zero hand-typed benchmark numbers are permitted in prose.

## Quality & Reproducibility Gates

- **Closed Verdict Enum**: `PASS | FAIL | REFUSED | TIMEOUT | UNSUPPORTED` — every non-`PASS` verdict requires an executed command receipt and blocker reference.
- **Full Integrity**: Every binary, model shard, and raw log is hashed with full 64-character SHA-256 digests verified by `scripts/ci-check-receipts.sh`.
- **Zero Hand-Typed Numbers**: Enforced by `scripts/ci-check-claims.sh` with a planted-failure `--self-test`.
- **Privacy Hygiene**: Personal host paths are stripped from all public receipts (standardized host key `gx10-gb10-128g`).

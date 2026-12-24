# qwen4-benchmark

Benchmark receipts for Qwen4-35B-A3B and the scoreboard book made from them.
Everything here is public: no host name, user name, home path or inner address. Name a machine by its kind.

## Layout
- `src/lib.rs` the `qwen4-bench` harness; `src/main.rs` stays at 25 lines or fewer
- `book/src/` the pages; `book/generated/` the tables, written by `cargo run -- render`, never by hand
- `evidence/receipts/` run receipts; each folder that holds files has a `SHA256SUMS`
- `contracts/qwen4-benchmark-v1.yaml` cells, fairness rules and the verdicts `PASS`, `FAIL`, `REFUSED`, `TIMEOUT`, `UNSUPPORTED`

## What a page may claim
- A figure comes from a run whose log or receipt lies under `evidence/`, and the page names that file.
- A figure worked out from other figures says so. It is never set beside a measured one as if it were a run.
- No run yet: write "not measured". Never type an output block by hand.
- `ci-check-claims.sh` refuses hand-typed figures with a unit such as `tok/s` in `README.md` and `book/src/`; do not word around it.
- Never delete or move an evidence file. A redacted receipt gets its new digest and says "redacted".

## Checks before a pull request
```text
for s in scripts/*.sh; do bash -n "$s"; done
scripts/ci-check-receipts.sh --self-test && scripts/ci-check-receipts.sh
scripts/ci-check-claims.sh --self-test && scripts/ci-check-claims.sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo llvm-cov --lib --fail-under-lines 100
cargo deny check
cargo run -- render --check
mdbook build book
```

## Git and search
- A change goes by branch and pull request; the `gate` job of `ci.yml` needs the other three jobs.
- For code search use `pmat query`.

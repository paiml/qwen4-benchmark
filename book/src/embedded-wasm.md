# Embedded WASM SIMD128 Qwen Path

Low-power embedded WebAssembly (`wasm32-unknown-unknown`, `+simd128`, `wasm-opt -O3`)
quantized inference kernels for `aprender-serve`, targeting edge and Jetson-class devices
with minimal binary footprint and bounded WASM linear memory.

## Implemented Kernels (`paiml/aprender`)

| Branch | Scope | Highlights |
|---|---|---|
| `agy/wasm32-serve-minimal-build` | Minimal `wasm32-unknown-unknown` build | Moves `trueno/gpu` to non-`wasm32` targets, enables `getrandom/wasm_js`, gates mmap-only SafeTensors paths fail-closed |
| `agy/wasm32-simd128-quant-kernels` | `Q4_K×Q8_K` + `Q8_0×Q8_0` SIMD128 | Uses `i32x4_dot_i16x8` + pairwise widening reductions; `2.34x` (`Q4_K×Q8_K`), `2.71x` (`bsums`), `6.96x` (`Q8_0` LM head, bit-identical) |
| `agy/wasm32-simd128-q6k-q4k-f32` | `Q6_K×f32` + `Q4_K×f32` SIMD128 | Vectorized 6-bit/4-bit nibble unpack + `f32x4` accumulation; `4.32x` (`Q6_K`), `3.10x` (`Q4_K×f32`), `3.56x` E2E prefill, `3.53x` E2E decode |

## Verified Receipts

All raw JSON timings, binary sizes, peak linear memory counts, parity errors, and full
64-character `.wasm` SHA-256 digests are committed and hash-verified under:

- [`evidence/receipts/embedded-wasm-simd128/SHA256SUMS`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/SHA256SUMS)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-final.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-final.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e.json)

## Jetson On-Device Power Telemetry (`NOT_RUN`)

Live NVIDIA Jetson power telemetry (`nvpmodel -q`, `tegrastats`, INA3221 sysfs rails)
is currently **`NOT_RUN`** pending Jetson LAN recovery. The self-tested, zero-Python
capture harness is committed at `scripts/run-jetson-wasm-power.sh`:

```bash
./scripts/run-jetson-wasm-power.sh --self-test
./scripts/run-jetson-wasm-power.sh <wasm_path> <bench_js> <out_json> [label]
```

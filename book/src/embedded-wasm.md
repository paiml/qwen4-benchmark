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
| `agy/wasm32-simd128-qwen4-gdn` | Qwen4 GDN recurrent step SIMD128 | 2-pass row-fused, zero-allocation `f32x4` state update + readout (`S = exp(g) * S + beta * (v - S^T k) * k^T`, `o = S^T q * scale`); `4.25x` speedup on exact Qwen4-35B-A3B head geometry (`nk=16, dk=128, nv=32, dv=128`) |
| `agy/wasm32-simd128-qwen4-hc-attn` | Qwen4 HC & QSA attention SIMD128 | 2×`f32x4` unrolled `dot_f32_fast` / `axpy_f32_fast` / `weighted_sum_rows_fast`; `1.14x` bit-identical on 40-layer Qwen4 HC (`S=4, D=2048`) + QSA `attend_head` |
| `agy/wasm32-simd128-act-quant-norm` | Activation quant, `bsums`, zero-alloc `RMSNorm` | `f32x4_abs`/`f32x4_max` + `i8x16_narrow_i16x8` + pairwise `bsums` + zero-alloc `f32x4` `RMSNorm`; `4.40x` (`Q8_K`), `3.86x` (`Q8_0`), `5.04x` (`bsums`), `2.13x` (`RMSNorm`), all bit-identical |
| `agy/wasm32-simd128-q40-q5k` | `Q4_0×Q8_0` + `Q5_K×f32` SIMD128 | Completes the full embedded GGUF quant zoo: `i32x4_dot_i16x8` `Q4_0` (`5.74x` bit-identical) + 5-bit `Q5_K` unpack (`4.08x`) |
| `agy/wasm32-simd128-rope-swiglu-softmax` (`#9165`) | RoPE + SwiGLU + Softmax SIMD128 | 4-wide `f32x4` complex RoPE (`3.45x` bit-identical), Cody-Waite degree-6 `exp_f32x4` SwiGLU (`3.26x` bit-identical) & 3-pass Softmax (`2.75x`, `max_abs_err = 2.38e-7`) |
| `agy/wasm32-simd128-kv-attention` (`#9166`) | KV-Cache GQA/MHA Attention SIMD128 | 4-way unrolled `f32x4` `kv_dot_f32` + 2-way `kv_axpy_f32` + zero-alloc `kv_attention_head_f32`; `5.59x` (`dot+axpy` bit-identical), `3.35x` (`c512`), `2.91x` (`c2048`), `max_abs_err = 1.66e-8` |
| `agy/wasm32-simd128-bookend-argmax-bf16` (`#9171`) | Bookend `argmax` + `BF16`/`F16` SIMD128 | Closes full SIMD128 token-in -> token-out: zero-alloc `BF16` dot (`49.37x`), `BF16->F32` (`12.35x`), `F16->F32` (`2.67x`), vocab `argmax` (`1.65x`, `V=151,936`/`248,320`), all bit-identical; full Qwen4 token-in->token-out E2E `5.18x` (`-O3`) / `5.15x` (`-Oz`, smaller raw `.wasm`) |
| `agy/wasm32-simd128-prefill-gemm4` (`#9174`) | 4-Token Batched Prefill `Q4_K`/`Q8_0` GEMM | Reuses unpacked weight blocks across 4 prompt tokens in registers; on top of SIMD128 `dot1`, ARM64 GB10 NEON gains `1.315x` (`Q4_K pp64`) and `1.306x` (`Q8_0 pp256`), bit-identical |
| `agy/wasm32-simd128-prefill-q6k-q4k-f32` (`#9186`) | 4-Token Batched Prefill `Q6_K×f32` + `Q4_K×f32` GEMM | Unpacks each 256-element super-block once into 4 `f32x4` weight vectors and accumulates 4 prompt tokens in registers; over SIMD128 `dot1`, Apple M4 gains `2.051x` (`Q4_K×f32 pp256`), ARM64 GB10 gains `1.999x` (`Q6_K×f32 pp256`), x86_64 gains `1.489x` (`Q4_K×f32 pp64`) |
| `agy/wasm32-simd128-prefill-q5k-q80-f32` (`#9201`) | 4-Token Batched Prefill `Q5_K×f32` + `Q8_0×f32` GEMM | Completes 4-token batched prefill across every Qwen4 quant family (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`): `Q5_K×f32 pp256` gains `2.464x` (x86_64) / `2.175x` (ARM64 GB10) / `2.239x` (Apple M4) over SIMD128 `dot1`; `Q8_0×f32 pp256` gains `7.096x` (x86_64) / `7.542x` (ARM64 GB10) / `8.780x` (Apple M4) over scalar `dot1` |
| `agy/wasm32-simd128-fused-rmsnorm-q8` (`#9216`) | Fused `RMSNorm` + `Q8_0` In-Place Quantization | Eliminates the intermediate normalized `f32` buffer by keeping 32-element blocks in 8 `f32x4` registers; over already-SIMD128 unfused `rms_norm_into + quantize_activations_q8_0`, gains `1.842x` (x86_64) / `1.436x` (Apple M4) / `1.207x` (ARM64 GB10), bit-identical |

## Verified Receipts

All raw JSON timings, binary sizes, peak linear memory counts, parity errors, and full
64-character `.wasm` SHA-256 digests are committed and hash-verified under:

- [`evidence/receipts/embedded-wasm-simd128/SHA256SUMS`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/SHA256SUMS)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-final.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-final.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-jetson-wasm-e2e.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-gdn-wasm-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-gdn-wasm-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-gdn-wasm-simd128.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-gdn-wasm-simd128.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-hc-wasm-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-hc-wasm-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-hc-wasm-simd128.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-hc-wasm-simd128.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-act-quant-norm-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-act-quant-norm-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-act-quant-norm.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-act-quant-norm.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q40-q5k-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q40-q5k-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q40-q5k.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q40-q5k.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-rope-swiglu-softmax-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-rope-swiglu-softmax-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-rope-swiglu-softmax.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-rope-swiglu-softmax.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-kv-attn-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-kv-attn-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-kv-attn.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-kv-attn.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-bookend-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-bookend-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-bookend-after.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-bookend-after.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-wasm-token-e2e-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-wasm-token-e2e-before.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-wasm-token-e2e-O3.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-wasm-token-e2e-O3.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen4-wasm-token-e2e-Oz.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen4-wasm-token-e2e-Oz.json)

### Real ARM64 Silicon (`gx10-a5b5`, NVIDIA GB10 Cortex-X925/A725, `aarch64` V8 WASM SIMD128 -> NEON)

- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-qwen4-e2e-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-qwen4-e2e-before.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-qwen4-e2e-O3.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-qwen4-e2e-O3.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-qwen4-e2e-Oz.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-qwen4-e2e-Oz.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-bookend-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-bookend-before.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-bookend-after.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-bookend-after.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-kv-attn-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-kv-attn-before.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-kv-attn-after.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-kv-attn-after.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-prefill-gemm4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-prefill-gemm4-x86.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-prefill-gemm4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-prefill-gemm4.json)

### 3-Architecture Live Silicon Matrix (`x86_64` vs `ARM64 GB10` vs `Apple Silicon M4`)

All three hosts run the exact same SHA-256 `.opt.wasm` binaries on identical Node.js `v22.13.1` V8 WASM SIMD128:

| Workload | `x86_64` (`lambda-labs`) | `ARM64 GB10` (`gx10`, Cortex-X925) | `Apple Silicon M4` (`mini`, ARM64 NEON) |
|---|---|---|---|
| Full Qwen4 Token E2E (`-O3` vs scalar) | `5.18x` | `8.36x` | `4.81x` |
| Full Qwen4 Token E2E (`-Oz` vs scalar) | `5.15x` | `3.72x` | `4.76x` |
| Vocab `argmax` (`V=248,320`, bit-identical) | `1.65x` | `3.69x` | `12.99x` |
| Zero-alloc `BF16` dot (`D=4096`, bit-identical) | `49.37x` | `12.69x` | `39.21x` |
| GQA KV-Cache Attention (`c512` / `c2048`) | `3.35x` / `2.91x` | `3.28x` / `2.64x` | `3.02x` / `3.05x` |
| 4-Token Prefill `Q8_0` (`pp256` vs SIMD128 `dot1`) | `1.217x` | `1.306x` | `1.192x` |
| 4-Token Prefill `Q6_K×f32` (`pp256` vs SIMD128 `dot1`, `#9186`) | `1.262x` | `1.999x` | `1.940x` |
| 4-Token Prefill `Q4_K×f32` (`pp256` vs SIMD128 `dot1`, `#9186`) | `1.474x` | `1.985x` | `2.051x` |
| 4-Token Prefill `Q5_K×f32` (`pp256` vs SIMD128 `dot1`, `#9201`) | `2.464x` | `2.175x` | `2.239x` |
| 4-Token Prefill `Q8_0×f32` (`pp256` vs scalar `dot1`, `#9201`) | `7.096x` | `7.542x` | `8.780x` |
| Fused `RMSNorm + Q8_0` (vs SIMD128 unfused, `#9216`) | `1.842x` | `1.207x` | `1.436x` |

### Apple Silicon M4 (`mini`, `arm64` V8 WASM SIMD128 -> Apple NEON)

- [`evidence/receipts/embedded-wasm-simd128/mini-m4-qwen4-e2e-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-qwen4-e2e-before.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-qwen4-e2e-O3.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-qwen4-e2e-O3.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-qwen4-e2e-Oz.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-qwen4-e2e-Oz.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-bookend-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-bookend-before.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-bookend-after.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-bookend-after.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-kv-attn-before.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-kv-attn-before.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-kv-attn-after.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-kv-attn-after.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-prefill-gemm4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-prefill-gemm4.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-prefill-f32-gemm4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-prefill-f32-gemm4-x86.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-prefill-f32-gemm4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-prefill-f32-gemm4.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-prefill-f32-gemm4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-prefill-f32-gemm4.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-prefill-q5k-q80-gemm4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-prefill-q5k-q80-gemm4-x86.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-prefill-q5k-q80-gemm4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-prefill-q5k-q80-gemm4.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-prefill-q5k-q80-gemm4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-prefill-q5k-q80-gemm4.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-rmsnorm-q8-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-rmsnorm-q8-x86.json)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-rmsnorm-q8-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-rmsnorm-q8-fused.json)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-rmsnorm-q8-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-rmsnorm-q8-fused.json)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-rmsnorm-q8k-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-rmsnorm-q8k-x86.json) (`3.21x`, bit-identical, `#9224`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-rmsnorm-q8k-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-rmsnorm-q8k-fused.json) (`1.26x`, bit-identical, `#9224`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-rmsnorm-q8k-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-rmsnorm-q8k-fused.json) (`1.03x`, bit-identical, `#9224`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-rmsnorm-q8k-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-rmsnorm-q8k-fused.json) (`1.23x`, bit-identical, `#9224`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-swiglu-q8-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-swiglu-q8-fused.json) (`2.00x` `Q8_K+bsums`, `#9228`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-swiglu-q8-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-swiglu-q8-x86.json) (`1.28x` `Q8_K+bsums`, `#9228`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-swiglu-q8-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-swiglu-q8-fused.json) (`1.08x` `Q8_K+bsums`, `#9228`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-swiglu-q8-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-swiglu-q8-fused.json) / [`jetson-swiglu-q8-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-swiglu-q8-power.json) (`1.08x` `Q8_K+bsums`, live Jetson `tegrastats`, `#9228`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-qk-rope-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-qk-rope-fused.json) (`1.59x` QK-RMSNorm+RoPE, `#9229`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-qk-rope-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-qk-rope-fused.json) (`1.54x` QK-RMSNorm+RoPE, `#9229`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-qk-rope-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-qk-rope-x86.json) (`1.41x` QK-RMSNorm+RoPE, `#9229`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-qk-rope-fused.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qk-rope-fused.json) / [`jetson-qk-rope-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qk-rope-power.json) (`1.35x` QK-RMSNorm+RoPE, live Jetson `tegrastats`, `#9229`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-matvec4.json) (`1.15x` 4-row `Q8_0`/`Q4_0` decode GEMV, bit-identical, `#9238`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-matvec4.json) (`1.18x` `Q8_0` / `1.13x` `Q4_0`, bit-identical, `#9238`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-matvec4-x86.json) (`1.21x` `Q4_0` / `1.16x` `Q8_0`, bit-identical, `#9238`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-matvec4.json) / [`jetson-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-matvec4-power.json) (`1.11x` `Q8_0` / `1.09x` `Q4_0`, live Jetson `tegrastats`, `#9238`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q4k-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q4k-matvec4-x86.json) (`1.34x` 4-row `Q4_K × Q8_K` decode GEMV with precomputed `bsums`, `#9245`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-q4k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-q4k-matvec4.json) (`1.12x` 4-row `Q4_K × Q8_K` decode GEMV, `#9245`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-q4k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-q4k-matvec4.json) (`1.12x` 4-row `Q4_K × Q8_K` decode GEMV, `#9245`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-q4k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q4k-matvec4.json) / [`jetson-q4k-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q4k-matvec4-power.json) (`1.11x` 4-row `Q4_K × Q8_K` decode GEMV, live Jetson `tegrastats`, `#9245`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-q6k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-q6k-matvec4.json) (`1.20x` 4-row `Q6_K × f32` decode GEMV, `#9247`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q6k-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q6k-matvec4-x86.json) (`1.20x` 4-row `Q6_K × f32` decode GEMV, `#9247`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-q6k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-q6k-matvec4.json) (`1.19x` 4-row `Q6_K × f32` decode GEMV, `#9247`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-q6k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q6k-matvec4.json) / [`jetson-q6k-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q6k-matvec4-power.json) (`1.10x` 4-row `Q6_K × f32` decode GEMV, live Jetson `tegrastats`, `#9247`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-q5k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-q5k-matvec4.json) (`1.24x` 4-row `Q5_K × f32` decode GEMV, `#9278`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-q5k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-q5k-matvec4.json) (`1.22x` 4-row `Q5_K × f32` decode GEMV, `#9278`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-q5k-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q5k-matvec4.json) / [`jetson-q5k-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q5k-matvec4-power.json) (`1.19x` 4-row `Q5_K × f32` decode GEMV, live Jetson `tegrastats`, `#9278`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q5k-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q5k-matvec4-x86.json) (`1.17x` 4-row `Q5_K × f32` decode GEMV, `#9278`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q4k-f32-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q4k-f32-matvec4-x86.json) (`1.69x` 4-row `Q4_K × f32` decode GEMV, `#9289`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-q4k-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q4k-f32-matvec4.json) / [`jetson-q4k-f32-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q4k-f32-matvec4-power.json) (`1.30x` 4-row `Q4_K × f32` decode GEMV, live Jetson `tegrastats`, `#9289`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-q4k-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-q4k-f32-matvec4.json) (`1.27x` 4-row `Q4_K × f32` decode GEMV, `#9289`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-q4k-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-q4k-f32-matvec4.json) (`1.23x` 4-row `Q4_K × f32` decode GEMV, `#9289`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-q80-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-q80-f32-matvec4.json) (`6.14x` 4-row `Q8_0 × f32` decode GEMV, `#9297`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-q80-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-q80-f32-matvec4.json) (`4.45x` 4-row `Q8_0 × f32` decode GEMV, `#9297`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q80-f32-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q80-f32-matvec4-x86.json) (`4.13x` 4-row `Q8_0 × f32` decode GEMV, `#9297`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-q80-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q80-f32-matvec4.json) / [`jetson-q80-f32-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q80-f32-matvec4-power.json) (`3.10x` 4-row `Q8_0 × f32` decode GEMV, live Jetson `tegrastats`, `#9297`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-q40-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-q40-f32-matvec4.json) (`8.27x` bit-identical 4-row `Q4_0 × f32` decode GEMV, `#9305`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-q40-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-q40-f32-matvec4.json) (`6.64x` bit-identical 4-row `Q4_0 × f32` decode GEMV, `#9305`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-q40-f32-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-q40-f32-matvec4-x86.json) (`5.82x` bit-identical 4-row `Q4_0 × f32` decode GEMV, `#9305`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-q40-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q40-f32-matvec4.json) / [`jetson-q40-f32-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-q40-f32-matvec4-power.json) (`3.48x` bit-identical 4-row `Q4_0 × f32` decode GEMV, live Jetson `tegrastats`, `#9305`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-bf16-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-bf16-matvec4.json) (`8.27x` bit-identical 4-row `BF16 × f32` decode GEMV in `QMat::matvec`, `#9310`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-bf16-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-bf16-matvec4.json) (`7.68x` bit-identical 4-row `BF16 × f32` decode GEMV, `#9310`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-bf16-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-bf16-matvec4-x86.json) (`7.27x` bit-identical 4-row `BF16 × f32` decode GEMV, `#9310`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-bf16-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-bf16-matvec4.json) / [`jetson-bf16-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-bf16-matvec4-power.json) (`3.56x` bit-identical 4-row `BF16 × f32` decode GEMV, live Jetson `tegrastats`, `#9310`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-f32-matvec4.json) (`8.38x` bit-identical 4-row `F32 × f32` decode GEMV in `QMat::matvec`, `#9316`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-f32-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-f32-matvec4-x86.json) (`7.37x` bit-identical 4-row `F32 × f32` decode GEMV, `#9316`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-f32-matvec4.json) (`6.52x` bit-identical 4-row `F32 × f32` decode GEMV, `#9316`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-f32-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-f32-matvec4.json) / [`jetson-f32-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-f32-matvec4-power.json) (`4.25x` bit-identical 4-row `F32 × f32` decode GEMV, live Jetson `tegrastats`, `#9316`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-f16-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-f16-matvec4.json) (`5.23x` bit-identical 4-row `F16 × f32` decode GEMV in `QMat::matvec`, `#9329`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-f16-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-f16-matvec4-x86.json) (`4.84x` bit-identical 4-row `F16 × f32` decode GEMV, `#9329`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-f16-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-f16-matvec4.json) (`3.99x` bit-identical 4-row `F16 × f32` decode GEMV, `#9329`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-f16-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-f16-matvec4.json) / [`jetson-f16-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-f16-matvec4-power.json) (`2.61x` bit-identical 4-row `F16 × f32` decode GEMV, live Jetson `tegrastats`, `#9329`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-iq4nl-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-iq4nl-matvec4.json) (`7.66x` bit-identical 4-row `IQ4_NL × f32` `i8x16_swizzle` LUT decode GEMV in `QMat::matvec`, `#9353`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-iq4nl-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-iq4nl-matvec4.json) (`6.30x` bit-identical 4-row `IQ4_NL × f32` decode GEMV, `#9353`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-iq4nl-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-iq4nl-matvec4-x86.json) (`5.61x` bit-identical 4-row `IQ4_NL × f32` decode GEMV, `#9353`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-iq4nl-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-iq4nl-matvec4.json) / [`jetson-iq4nl-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-iq4nl-matvec4-power.json) (`3.63x` bit-identical 4-row `IQ4_NL × f32` decode GEMV, live Jetson `tegrastats`, `#9353`)
- [`evidence/receipts/embedded-wasm-simd128/mini-m4-iq4xs-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/mini-m4-iq4xs-matvec4.json) (`7.18x` bit-identical 4-row `IQ4_XS × f32` `i8x16_swizzle` LUT decode GEMV in `QMat::matvec_wasm`, `#9361`)
- [`evidence/receipts/embedded-wasm-simd128/gx10-arm64-iq4xs-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/gx10-arm64-iq4xs-matvec4.json) (`5.42x` bit-identical 4-row `IQ4_XS × f32` decode GEMV, `#9361`)
- [`evidence/receipts/embedded-wasm-simd128/qwen-wasm-iq4xs-matvec4-x86.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/qwen-wasm-iq4xs-matvec4-x86.json) (`4.52x` bit-identical 4-row `IQ4_XS × f32` decode GEMV, `#9361`)
- [`evidence/receipts/embedded-wasm-simd128/jetson-iq4xs-matvec4.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-iq4xs-matvec4.json) / [`jetson-iq4xs-matvec4-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-iq4xs-matvec4-power.json) (`3.18x` bit-identical 4-row `IQ4_XS × f32` decode GEMV, live Jetson `tegrastats`, `#9361`)

## Jetson On-Device Power Telemetry (LIVE — Jetson Orin Nano Super)

Live NVIDIA Jetson power telemetry (`nvpmodel -q` `MAXN_SUPER`, `/usr/bin/tegrastats`
sampling `VDD_IN` via `ina3221/1-0040`, Node v22.13.1 V8 WASM SIMD128) is captured on
real **NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super** silicon
(`L4T R36.5.0`, ARM64 Cortex-A78AE) using `scripts/run-jetson-wasm-power.sh`:

| Workload | Speedup (Throughput) | Energy Efficiency Gain | Receipt |
|---|---|---|---|
| Qwen Multi-Layer E2E (`Q4_K`/`Q6_K`/`Q8_0` LM head) | **`2.87x`** | **`2.90x`** | [`jetson-qwen-e2e-after-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen-e2e-after-power.json) vs [`before`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen-e2e-before-power.json) |
| Qwen4 Token-In -> Token-Out E2E (`-O3`) | **`3.09x`** | **`3.09x`** | [`jetson-qwen4-e2e-simd-O3-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen4-e2e-simd-O3-power.json) vs [`before`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen4-e2e-before-power.json) |
| Qwen4 Token-In -> Token-Out E2E (`-Oz`) | **`1.70x`** | **`1.71x`** | [`jetson-qwen4-e2e-simd-Oz-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen4-e2e-simd-Oz-power.json) |
| Qwen Multi-Layer E2E (Low-Load Uncontended) | **`2.97x`** | **`3.20x`** | [`jetson-qwen-e2e-after-idle-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen-e2e-after-idle-power.json) vs [`before`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen-e2e-before-idle-power.json) |
| Qwen4 Token-In -> Token-Out E2E (`-O3`, Low-Load) | **`3.05x`** | **`3.51x`** | [`jetson-qwen4-e2e-simd-O3-idle-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen4-e2e-simd-O3-idle-power.json) vs [`before`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen4-e2e-before-idle-power.json) |
| Qwen4 Token-In -> Token-Out E2E (`-Oz`, Low-Load) | **`3.01x`** | **`3.61x`** | [`jetson-qwen4-e2e-simd-Oz-idle-power.json`](https://github.com/paiml/qwen4-benchmark/blob/main/evidence/receipts/embedded-wasm-simd128/jetson-qwen4-e2e-simd-Oz-idle-power.json) |

Exact watts, efficiency, and joules-per-token figures are stored verbatim in the
SHA-256-verified JSON receipts above. Reproduce on any Jetson device via:

```bash
./scripts/run-jetson-wasm-power.sh --self-test
./scripts/run-jetson-wasm-power.sh <wasm_path> <bench_js> <out_json> [label]
```

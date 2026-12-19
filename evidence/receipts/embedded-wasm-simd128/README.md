# Embedded WASM SIMD128 Qwen Receipts (`aprender-serve`)

Host-captured WebAssembly (`wasm32-unknown-unknown`, `-C target-feature=+simd128`,
`wasm-opt -O3`) micro-kernel and end-to-end embedded Qwen transformer receipts
executed on Node.js v22.13.1 (V8 WASM SIMD128).

## Provenance

- **Source branches (`paiml/aprender`)**:
  - `agy/wasm32-serve-minimal-build` (`42ed30a280`) — enables minimal `wasm32-unknown-unknown` build
  - `agy/wasm32-simd128-quant-kernels` (`30f02716e9`) — WASM SIMD128 `Q4_K×Q8_K` (with & without precomputed `bsums`) and `Q8_0×Q8_0` (LM head)
  - `agy/wasm32-simd128-q6k-q4k-f32` (`a39d7a15d0`) — WASM SIMD128 `Q6_K×f32` (`v_proj`/`down_proj`/`output.weight`) and `Q4_K×f32`
  - `agy/wasm32-simd128-qwen4-gdn` (`bda159ad9d`) — WASM SIMD128 2-pass row-fused zero-allocation Qwen4 Gated DeltaNet (GDN) recurrent head step (`4.25x` speedup on exact Qwen4-35B-A3B head geometry)
  - `agy/wasm32-simd128-qwen4-hc-attn` (`4ecad392dd`) — WASM SIMD128 Qwen4 Hyper-Connections (`1.14x` bit-identical) and QSA sparse-attention dot/weighted-sum
  - `agy/wasm32-simd128-act-quant-norm` (`0606e37942`) — WASM SIMD128 `Q8_K` (`4.40x`), `Q8_0` (`3.86x`), `bsums` (`5.04x`), and zero-allocation `RMSNorm` (`2.13x`), all bit-identical
  - `agy/wasm32-simd128-q40-q5k` (`7970312a4c`) — WASM SIMD128 `Q4_0×Q8_0` (`5.74x`, bit-identical) and `Q5_K×f32` (`4.08x`), completing 100% of the embedded GGUF quant zoo
  - `agy/wasm32-simd128-rope-swiglu-softmax` (`35bb7dad3d`, `paiml/aprender#9165`) — WASM SIMD128 `f32x4` RoPE (`3.45x`, bit-identical), Cody-Waite degree-6 `exp_f32x4` SwiGLU (`3.26x`, bit-identical), and 3-pass Softmax (`2.75x`, `max_abs_err = 2.38e-7`)
  - `agy/wasm32-simd128-kv-attention` (`fc42783094`, `paiml/aprender#9166`) — WASM SIMD128 4-way unrolled `kv_dot_f32` + 2-way `kv_axpy_f32` + zero-alloc `kv_attention_head_f32` (`5.59x` `dot+axpy` bit-identical, `3.35x` GQA `c512`, `2.91x` GQA `c2048`, `max_abs_err = 1.66e-8`)
  - `agy/wasm32-simd128-bookend-argmax-bf16` (`33d1948e72`, `paiml/aprender#9171`) — WASM SIMD128 zero-alloc `BF16` dot (`49.37x`), `BF16->F32` (`12.35x`), `F16->F32` (`2.67x`), and `sampling::argmax` (`1.65x`, `V=151,936`/`248,320`), all bit-identical; closes 100% SIMD128 token-in -> token-out Qwen4 E2E (`5.18x` `-O3`, `5.15x` `-Oz`)
  - `agy/wasm32-simd128-prefill-gemm4` (`ae39de6119`, `paiml/aprender#9174`) — WASM SIMD128 4-token batched prompt-prefill `Q4_K×Q8_K` & `Q8_0×Q8_0` GEMM (`1.315x` `Q4_K pp64` / `19.91 GOPS` and `1.306x` `Q8_0 pp256` / `23.57 GOPS` on real ARM64 GB10 NEON over SIMD128 `dot1`, bit-identical)
  - `agy/wasm32-simd128-prefill-q6k-q4k-f32` (`b6566a2ca5`, `paiml/aprender#9186`) — WASM SIMD128 4-token batched prompt-prefill `Q6_K×f32` & `Q4_K×f32` GEMM (Apple M4 `2.051x` / `31.63 GOPS`, ARM64 GB10 `1.999x` / `28.22 GOPS`, x86_64 `1.489x` / `11.69 GOPS` over SIMD128 `dot1`)
  - `agy/wasm32-simd128-prefill-q5k-q80-f32` (`16f4919e79`, `paiml/aprender#9201`) — WASM SIMD128 4-token batched prompt-prefill `Q5_K×f32` & `Q8_0×f32` GEMM (`Q8_0×f32 pp256` `8.780x` / `38.88 GOPS` Apple M4, `7.542x` / `31.06 GOPS` ARM64 GB10, `7.096x` / `18.91 GOPS` x86_64; `Q5_K×f32 pp256` `2.464x` x86_64 / `2.239x` / `28.52 GOPS` M4 / `2.175x` / `24.97 GOPS` GB10)
  - `agy/wasm32-simd128-fused-rmsnorm-q8` (`00c7d009ea`, `paiml/aprender#9216`) — WASM SIMD128 fused `RMSNorm` + `Q8_0` in-place quantization (zero intermediate `norm` buffer; `1.842x` x86_64, `1.436x` / `19.90 GB/s` Apple M4, `1.207x` / `12.62 GB/s` ARM64 GB10 over SIMD128 unfused, bit-identical)
  - `agy/wasm32-simd128-fused-rmsnorm-q8k` (`dc9e80f2b1`, `paiml/aprender#9224`) — WASM SIMD128 fused `RMSNorm` + `Q8_K` + `bsums` in-place quantization (zero intermediate `norm` buffer; 4-architecture live silicon: `3.207x` / `18.65 GB/s` x86_64, `1.258x` / `17.83 GB/s` Apple M4, `1.231x` / `4.40 GB/s` Jetson Orin Nano Super, `1.028x` / `13.82 GB/s` ARM64 GB10 over SIMD128 unfused, bit-identical)
  - `agy/wasm32-simd128-fused-swiglu-q8` (`f93926eb5f`, `paiml/aprender#9228`) — WASM SIMD128 fused `SwiGLU` + `Q8_0` / `Q8_K` + `bsums` in-place quantization (zero intermediate F32 FFN hidden buffer; 4-architecture live silicon: `2.002x` / `9.31 GB/s` Apple M4, `1.275x` x86_64, `1.081x` / `7.58 GB/s` ARM64 GB10, `1.075x` live Jetson Orin Nano Super @ `7.35 W` `tegrastats` `VDD_IN` over SIMD128 unfused)
- **Artifacts**:
  - `qwen-jetson-wasm-before.json` — scalar baseline (`Q4_K×Q8_K`, `Q4_K×Q8_K` bsums, `Q8_0×Q8_0`)
  - `qwen-jetson-wasm-final.json` — WASM SIMD128 + `wasm-opt -O3` (`2.34x`, `2.71x`, `6.96x` speedup; bit-identical `Q8_0` checksum)
  - `qwen-jetson-wasm-e2e-before.json` — scalar baseline (`Q6_K`, `Q4_K×f32`, and 4-layer embedded Qwen prefill + decode with KV cache)
  - `qwen-jetson-wasm-e2e.json` — full WASM SIMD128 + `wasm-opt -O3` (`4.32x` `Q6_K`, `3.10x` `Q4_K×f32`, `3.56x` E2E prefill, `3.53x` E2E decode; exact `last_token_id` parity)
  - `qwen4-gdn-wasm-before.json` — 4-pass scalar Qwen4 GDN recurrent step baseline (`nk=16, dk=128, nv=32, dv=128`)
  - `qwen4-gdn-wasm-simd128.json` — 2-pass row-fused zero-allocation WASM SIMD128 Qwen4 GDN recurrent step (`4.25x` speedup, checksum `abs_err = 2.1e-8`)
  - `qwen4-hc-wasm-before.json` / `qwen4-hc-wasm-simd128.json` — Qwen4-35B-A3B 40-layer HC (`S=4, D=2048`, `1.14x` bit-identical)
  - `qwen-wasm-act-quant-norm-before.json` / `qwen-wasm-act-quant-norm.json` — activation quantization (`Q8_K` `4.40x`, `Q8_0` `3.86x`, `bsums` `5.04x`) + zero-alloc `RMSNorm` (`2.13x`), all bit-identical
  - `qwen-wasm-q40-q5k-before.json` / `qwen-wasm-q40-q5k.json` — `Q4_0×Q8_0` (`5.74x` bit-identical) and `Q5_K×f32` (`4.08x`)
  - `qwen-wasm-rope-swiglu-softmax-before.json` / `qwen-wasm-rope-swiglu-softmax.json` — `RoPE` (`3.45x` bit-identical), `SwiGLU` (`3.26x` bit-identical), and `Softmax` (`2.75x`, `max_abs_err = 2.38e-7`)
  - `qwen-wasm-kv-attn-before.json` / `qwen-wasm-kv-attn.json` — Qwen4 GQA (`16H/4KV/128D`) KV-cache attention `c512` (`3.35x`), `c2048` (`2.91x`), and `dot+axpy` (`5.59x` bit-identical, `max_abs_err = 1.66e-8`)
  - `qwen-wasm-bookend-before.json` / `qwen-wasm-bookend-after.json` — bookend kernels (`BF16` dot `49.37x`, `BF16->F32` `12.35x`, `F16->F32` `2.67x`, `argmax` `V=151,936`/`248,320` `1.65x`, all bit-identical)
  - `qwen4-wasm-token-e2e-before.json` / `qwen4-wasm-token-e2e-O3.json` / `qwen4-wasm-token-e2e-Oz.json` — full token-in -> token-out Qwen4 hybrid E2E decode exercising all 11 WASM PRs (`5.18x` at `-O3`, `5.15x` at `-Oz` with `-21.6 KB` smaller raw `.wasm`, `0 B` RAM overhead)
  - `gx10-arm64-qwen4-e2e-{before,O3,Oz}.json` — real ARM64 silicon (`gx10-a5b5`, NVIDIA GB10 Cortex-X925/A725, `aarch64` Node v22.13.1 V8 WASM SIMD128 -> NEON): `8.36x` full E2E speedup at `-O3` (`60.46 ms` -> `7.24 ms`, `3.31 MB` RAM), `3.72x` at `-Oz`
  - `gx10-arm64-bookend-{before,after}.json` — real ARM64 GB10 bookends (`BF16` dot `12.69x`, `BF16->F32` `5.26x`, vocab `argmax` `V=151,936`/`248,320` `3.69x`, all bit-identical)
  - `gx10-arm64-kv-attn-{before,after}.json` — real ARM64 GB10 GQA KV-cache attention (`c512` `3.28x` / `18.11 GOPS`, `c2048` `2.64x` / `11.42 GOPS`, `dot+axpy` `5.46x` bit-identical)
  - `qwen-wasm-prefill-gemm4-x86.json` / `gx10-arm64-prefill-gemm4.json` — 4-token batched prefill `Q4_K`/`Q8_0` GEMM (`1.315x` `Q4_K pp64`, `1.306x` `Q8_0 pp256` / `23.57 GOPS` on ARM64 GB10 NEON over SIMD128 `dot1`, bit-identical)
  - `mini-m4-qwen4-e2e-{before,O3,Oz}.json` — Apple Silicon M4 (`mini`, `arm64` Node v22.13.1 V8 WASM SIMD128 -> Apple NEON): `4.81x` full E2E speedup at `-O3` (`6,532.45 tok/s`, `0.1531 ms/tok`, `3.31 MB` RAM) and `4.76x` at `-Oz` (`6,462.14 tok/s`)
  - `mini-m4-bookend-{before,after}.json` — Apple M4 bookends (`argmax` `V=248,320` `12.99x` / `17.23 GB/s`, `BF16` dot `39.21x` / `22.50 GOPS`, `BF16->F32` `10.06x`, `F16->F32` `2.31x`, all bit-identical)
  - `mini-m4-kv-attn-{before,after}.json` — Apple M4 GQA KV-cache attention (`c512` `3.02x` / `20.32 GOPS`, `c2048` `3.05x` / `19.92 GOPS`, `dot+axpy` `5.55x` bit-identical)
  - `mini-m4-prefill-gemm4.json` — Apple M4 4-token batched prefill (`Q8_0 pp256` `1.192x` / `31.87 GOPS` over SIMD128 `dot1`, bit-identical)
  - `qwen-wasm-prefill-f32-gemm4-x86.json` / `gx10-arm64-prefill-f32-gemm4.json` / `mini-m4-prefill-f32-gemm4.json` — 3-architecture 4-token batched prefill `Q6_K×f32` & `Q4_K×f32` GEMM (`#9186`, up to `2.051x` / `31.63 GOPS` on Apple M4, `1.999x` / `28.22 GOPS` on ARM64 GB10, `1.489x` / `11.69 GOPS` on x86_64 over SIMD128 `dot1`)
  - `qwen-wasm-prefill-q5k-q80-gemm4-x86.json` / `gx10-arm64-prefill-q5k-q80-gemm4.json` / `mini-m4-prefill-q5k-q80-gemm4.json` — 3-architecture 4-token batched prefill `Q5_K×f32` & `Q8_0×f32` GEMM (`#9201`, `Q8_0×f32 pp256` up to `8.780x` / `38.88 GOPS` Apple M4, `7.542x` / `31.06 GOPS` ARM64 GB10, `7.096x` / `18.91 GOPS` x86_64; `Q5_K×f32 pp256` up to `2.464x` x86_64 / `2.239x` / `28.52 GOPS` M4 / `2.175x` / `24.97 GOPS` GB10)
  - `qwen-wasm-rmsnorm-q8-x86.json` / `gx10-arm64-rmsnorm-q8-fused.json` / `mini-m4-rmsnorm-q8-fused.json` — 3-architecture fused `RMSNorm + Q8_0` in-place quantization (`#9216`, `1.842x` x86_64, `1.436x` / `19.90 GB/s` Apple M4, `1.207x` / `12.62 GB/s` ARM64 GB10 over SIMD128 unfused, bit-identical)
  - `qwen-wasm-rmsnorm-q8k-x86.json` / `mini-m4-rmsnorm-q8k-fused.json` / `gx10-arm64-rmsnorm-q8k-fused.json` / `jetson-rmsnorm-q8k-fused.json` — 4-architecture fused `RMSNorm + Q8_K + bsums` in-place quantization (`#9224`, `3.207x` x86_64, `1.258x` Apple M4, `1.231x` Jetson Orin Nano Super, `1.028x` ARM64 GB10 over SIMD128 unfused, bit-identical)
  - `qwen-wasm-swiglu-q8-x86.json` / `mini-m4-swiglu-q8-fused.json` / `gx10-arm64-swiglu-q8-fused.json` / `jetson-swiglu-q8-fused.json` / `jetson-swiglu-q8-power.json` — 4-architecture fused `SwiGLU + Q8_0 / Q8_K + bsums` (`#9228`, `2.002x` Apple M4, `1.275x` x86_64, `1.081x` ARM64 GB10, `1.075x` live Jetson Orin Nano Super @ `7.346 W` `tegrastats` `VDD_IN`)
- **Jetson on-device power telemetry (`tegrastats` / INA3221 `W`, `tok/s/W`, `J/tok`)**:
  - Status: **LIVE CAPTURED** on **NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super** (L4T `R36.5.0`, `NV Power Mode: MAXN_SUPER`, live `/usr/bin/tegrastats` `VDD_IN` via `ina3221/1-0040`, Node v22.13.1 V8 WASM SIMD128):
    - Under concurrent CI load (`~11.2–11.4 W`): `jetson-qwen-e2e-{before,after}-power.json` (`2.865x` throughput, `2.900x` energy efficiency) and `jetson-qwen4-e2e-{before,simd-O3,simd-Oz}-power.json` (`3.091x` throughput and `3.091x` energy efficiency at `-O3`)
    - Uncontended low-load (`8.97–9.45 W`): `jetson-qwen-e2e-{before,after}-idle-power.json` (`2.973x` throughput, `3.199x` energy efficiency, `33.19 -> 98.68 tok/s`, `3.44 -> 11.00 tok/s/W`, `0.2909 -> 0.0909 J/tok`) and `jetson-qwen4-e2e-{before,simd-O3,simd-Oz}-idle-power.json` (`3.51x` at `-O3` / `120.48 tok/s/W`; **`3.61x` at `-Oz` / `123.80 tok/s/W`**, `0.0081 J/tok`)
  - Zero-Python telemetry harness: `scripts/run-jetson-wasm-power.sh` (`LC_ALL=C` hardened, `--self-test` verified on Jetson).

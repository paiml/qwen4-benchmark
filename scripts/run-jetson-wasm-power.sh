#!/usr/bin/env bash
# Zero-Python Jetson embedded WASM Qwen power & throughput harness.
# Samples Jetson INA3221 sysfs power rails (or tegrastats fallback) while
# executing the compiled .wasm Qwen benchmark via Node.js V8 WASM SIMD128.
set -euo pipefail
export LC_ALL=C

usage() {
  cat <<'EOF'
Usage:
  run-jetson-wasm-power.sh --self-test
  run-jetson-wasm-power.sh <wasm_path> <bench_js_path> <out_json> [label]
EOF
}

parse_tegrastats_mw() {
  # Extracts VDD_IN / POM_5V_IN / VIN_SYS_5V0 instantaneous mW from tegrastats lines.
  awk '
    {
      for (i = 1; i <= NF; i++) {
        if ($i == "VDD_IN" || $i == "POM_5V_IN" || $i == "VIN_SYS_5V0") {
          split($(i+1), a, "/")
          gsub(/[^0-9.]/, "", a[1])
          if (a[1] + 0 > 0) {
            sum += a[1] + 0
            if (a[1] + 0 > peak) peak = a[1] + 0
            n++
          }
        }
      }
    }
    END {
      if (n == 0) { exit 2 }
      printf "%.4f %.4f %d\n", (sum / n) / 1000.0, peak / 1000.0, n
    }
  '
}

read_ina3221_mw() {
  # Reads Jetson INA3221 sysfs rails (mV * mA / 1000 = mW) when available.
  local total_mw="0"
  local found=0
  local hwmon
  for hwmon in /sys/bus/i2c/drivers/ina3221*/*/hwmon/hwmon*; do
    [ -d "$hwmon" ] || continue
    local ch
    for ch in 1 2 3; do
      local vf="${hwmon}/in${ch}_input"
      local cf="${hwmon}/curr${ch}_input"
      if [ -r "$vf" ] && [ -r "$cf" ]; then
        local mv ma
        mv=$(cat "$vf")
        ma=$(cat "$cf")
        total_mw=$(awk -v t="$total_mw" -v v="$mv" -v c="$ma" 'BEGIN{printf "%.3f", t + (v * c) / 1000.0}')
        found=$((found + 1))
      fi
    done
  done
  if [ "$found" -eq 0 ]; then
    return 1
  fi
  printf '%s\n' "$total_mw"
}

self_test() {
  # 1. Known-good tegrastats parsing
  local good_out
  good_out=$(printf 'RAM 1000/8000MB VDD_IN 7500mW/7400mW CPU 10%%\nRAM 1000/8000MB VDD_IN 8500mW/7900mW CPU 20%%\n' | parse_tegrastats_mw)
  local mean_w peak_w samples
  read -r mean_w peak_w samples <<<"$good_out"
  if [ "$mean_w" != "8.0000" ] || [ "$peak_w" != "8.5000" ] || [ "$samples" != "2" ]; then
    echo "SELF-TEST FAIL: unexpected tegrastats parse: $good_out" >&2
    exit 1
  fi

  # 2. Anti-vacuity: empty/bad input MUST fail loudly (exit non-zero)
  if printf 'NO_POWER_DATA_HERE\n' | parse_tegrastats_mw >/dev/null 2>&1; then
    echo "SELF-TEST FAIL: vacuous tegrastats input did not fail" >&2
    exit 1
  fi

  # 3. Efficiency math check: 16 tok/s at 8.0 W => 2.0000 tok/s/W, 0.5000 J/tok
  local eff
  eff=$(awk 'BEGIN{tok_s=16.0; w=8.0; printf "%.4f %.4f", tok_s/w, w/tok_s}')
  if [ "$eff" != "2.0000 0.5000" ]; then
    echo "SELF-TEST FAIL: efficiency math mismatch: $eff" >&2
    exit 1
  fi

  echo "SELF-TEST PASS: tegrastats parser, anti-vacuity guard, and tok/s/W math verified"
}

if [ "${1:-}" = "--self-test" ]; then
  self_test
  exit 0
fi

if [ "$#" -lt 3 ]; then
  usage >&2
  exit 2
fi

WASM_PATH="$1"
BENCH_JS="$2"
OUT_JSON="$3"
LABEL="${4:-jetson-wasm-power}"
TMP_ROOT="${TMPDIR:-/mnt/nvme-raid0/tmp/noah}"
mkdir -p "$TMP_ROOT"

for req in "$WASM_PATH" "$BENCH_JS"; do
  if [ ! -f "$req" ]; then
    echo "ERROR: missing required file: $req" >&2
    exit 1
  fi
done
command -v node >/dev/null 2>&1 || { echo "ERROR: node not found in PATH" >&2; exit 1; }

MODEL=$(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo "unknown")
L4T=$(head -n1 /etc/nv_tegra_release 2>/dev/null || echo "unknown")
NVPMODE=$(nvpmodel -q 2>/dev/null | head -n2 | tr '\n' ' ' || echo "unknown")
WASM_SHA=$(sha256sum "$WASM_PATH" | awk '{print $1}')

POWER_LOG="${TMP_ROOT}/jetson-power-$$.log"
BENCH_OUT="${TMP_ROOT}/jetson-bench-$$.json"
rm -f "$POWER_LOG" "$BENCH_OUT"

# Start power sampling in background (tegrastats preferred, INA3221 sysfs fallback)
SAMPLER_PID=""
POWER_SOURCE="NONE"
if command -v tegrastats >/dev/null 2>&1; then
  POWER_SOURCE="tegrastats"
  tegrastats --interval 100 >"$POWER_LOG" 2>/dev/null &
  SAMPLER_PID=$!
elif read_ina3221_mw >/dev/null 2>&1; then
  POWER_SOURCE="ina3221_sysfs"
  (
    while true; do
      mw=$(read_ina3221_mw || echo "0")
      printf 'VDD_IN %smW/%smW\n' "$mw" "$mw" >>"$POWER_LOG"
      sleep 0.1
    done
  ) &
  SAMPLER_PID=$!
fi

cleanup() {
  if [ -n "$SAMPLER_PID" ]; then
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

node "$BENCH_JS" "$WASM_PATH" "$LABEL" "$BENCH_OUT" >/dev/null
cleanup
SAMPLER_PID=""

if [ "$POWER_SOURCE" = "NONE" ] || [ ! -s "$POWER_LOG" ]; then
  echo "ERROR: no power telemetry samples collected (source=$POWER_SOURCE)" >&2
  exit 1
fi

read -r MEAN_W PEAK_W SAMPLES < <(parse_tegrastats_mw <"$POWER_LOG")
DECODE_TOK_S=$(awk -F: '/"(decode_tok_s|tok_s)"/{gsub(/[^0-9.]/,"",$2); print $2; exit}' "$BENCH_OUT")
if [ -z "$DECODE_TOK_S" ]; then
  echo "ERROR: decode_tok_s missing from $BENCH_OUT" >&2
  exit 1
fi

TOK_S_PER_W=$(awk -v t="$DECODE_TOK_S" -v w="$MEAN_W" 'BEGIN{printf "%.4f", t / w}')
JOULES_PER_TOK=$(awk -v t="$DECODE_TOK_S" -v w="$MEAN_W" 'BEGIN{printf "%.4f", w / t}')

cat >"$OUT_JSON" <<EOF
{
  "label": "${LABEL}",
  "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "jetson_model": "${MODEL}",
  "l4t_release": "${L4T}",
  "nvpmodel": "${NVPMODE}",
  "wasm_sha256": "${WASM_SHA}",
  "power_source": "${POWER_SOURCE}",
  "power_samples": ${SAMPLES},
  "mean_power_w": ${MEAN_W},
  "peak_power_w": ${PEAK_W},
  "decode_tok_s": ${DECODE_TOK_S},
  "tok_s_per_w": ${TOK_S_PER_W},
  "joules_per_tok": ${JOULES_PER_TOK},
  "bench_receipt": "${BENCH_OUT}"
}
EOF
cat "$OUT_JSON"

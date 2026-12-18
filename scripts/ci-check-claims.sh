#!/usr/bin/env bash
set -euo pipefail

# P1-5: Zero Hand-Typed Numbers Gate.
# Rejects numeric benchmark metric literals (tok/s, ms, GiB, MiB, %, ppl)
# in hand-authored Markdown files (README.md, book/src/**/*.md) outside {{#include}} blocks.
# Usage:
#   ./scripts/ci-check-claims.sh [TARGET_PATH...]
#   ./scripts/ci-check-claims.sh --self-test

check_single_file() {
    local file="$1"
    local hits
    hits="$(awk '
        BEGIN { in_fence = 0; fence = sprintf("%c%c%c", 96, 96, 96) }
        substr($0, 1, 3) == fence { in_fence = !in_fence; next }
        in_fence { next }
        /\{\{#include[[:space:]]/ { next }
        {
            if ($0 ~ /[0-9]+(\.[0-9]+)?[[:space:]]*(tok\/s|tokens\/s|ms|GiB|MiB|GB\/s|MB\/s|%|ppl\b)/) {
                print NR ": " $0
            }
        }
    ' "$file")"

    if [[ -n "$hits" ]]; then
        printf 'FAIL: hand-typed metric literal in %s (use {{#include}} from generated tables):\n%s\n' "$file" "$hits" >&2
        return 1
    fi
    return 0
}

check_markdown_files() {
    local checked=0
    local failures=0
    local path
    local md

    for path in "$@"; do
        if [[ -d "$path" ]]; then
            while IFS= read -r -d '' md; do
                checked=$((checked + 1))
                if ! check_single_file "$md"; then
                    failures=$((failures + 1))
                fi
            done < <(find "$path" -type f -name '*.md' -print0 | sort -z)
        elif [[ -f "$path" ]]; then
            checked=$((checked + 1))
            if ! check_single_file "$path"; then
                failures=$((failures + 1))
            fi
        else
            printf 'FAIL: target path does not exist: %s\n' "$path" >&2
            failures=$((failures + 1))
        fi
    done

    # Anti-vacuity: zero checked files is a failure
    if [[ "$checked" -eq 0 ]]; then
        printf 'FAIL: anti-vacuity violation — zero markdown files checked\n' >&2
        return 1
    fi

    if [[ "$failures" -gt 0 ]]; then
        return 1
    fi

    printf 'PASS: zero hand-typed metric claims across %d markdown files\n' "$checked"
    return 0
}

run_self_test() {
    local base_tmp="${RUNNER_TEMP:-${TMPDIR:-.}}"
    local test_dir
    local rc=0

    test_dir="$(mktemp -d "${base_tmp%/}/q4bm-claims-selftest.XXXXXX")"
    trap 'if [[ -n "${test_dir:-}" && -d "${test_dir:-}" ]]; then rm -r "$test_dir"; fi' EXIT

    # Test 1: Empty directory must FAIL (anti-vacuity)
    mkdir -p "${test_dir}/empty"
    if check_markdown_files "${test_dir}/empty" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: empty directory should have failed\n' >&2
        rc=1
    fi

    # Test 2: Planted throughput literal must FAIL
    mkdir -p "${test_dir}/bad_tps"
    printf '# Bench\n\nEngine achieved 42.5 tok/s on Qwen4.\n' > "${test_dir}/bad_tps/README.md"
    if check_markdown_files "${test_dir}/bad_tps/README.md" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: planted tok/s literal should have failed\n' >&2
        rc=1
    fi

    # Test 3: Planted latency literal must FAIL
    mkdir -p "${test_dir}/bad_ms"
    printf '# Bench\n\nTTFT was 123.4 ms.\n' > "${test_dir}/bad_ms/README.md"
    if check_markdown_files "${test_dir}/bad_ms/README.md" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: planted ms literal should have failed\n' >&2
        rc=1
    fi

    # Test 4: Planted memory literal must FAIL
    mkdir -p "${test_dir}/bad_mem"
    printf '# Bench\n\nPeak RSS was 24.8 GiB.\n' > "${test_dir}/bad_mem/README.md"
    if check_markdown_files "${test_dir}/bad_mem/README.md" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: planted GiB literal should have failed\n' >&2
        rc=1
    fi

    # Test 5: Clean markdown with {{#include}} must PASS
    mkdir -p "${test_dir}/good"
    printf '# Scoreboard\n\nAll numbers are generated from raw logs:\n\n{{#include ../generated/scoreboard.md}}\n' > "${test_dir}/good/index.md"
    if ! check_markdown_files "${test_dir}/good/index.md" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: valid markdown with {{#include}} should have passed\n' >&2
        rc=1
    fi

    if [[ "$rc" -ne 0 ]]; then
        return 1
    fi
    printf 'SELF-TEST PASS: ci-check-claims.sh (5/5 assertions)\n'
    return 0
}

main() {
    if [[ "${1:-}" == "--self-test" ]]; then
        run_self_test
        return $?
    fi
    if [[ "$#" -eq 0 ]]; then
        check_markdown_files README.md book/src
        return $?
    fi
    check_markdown_files "$@"
}

main "$@"

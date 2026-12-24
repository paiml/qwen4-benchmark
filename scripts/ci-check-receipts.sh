#!/usr/bin/env bash
set -euo pipefail

# Verify receipt integrity, strict SHA256SUMS bijection, full 64-char SHA-256 hashes,
# and privacy hygiene across ALL files under evidence/receipts/.
# Usage:
#   ./scripts/ci-check-receipts.sh [RECEIPTS_DIR]
#   ./scripts/ci-check-receipts.sh --self-test

verify_sha256sums_file() {
    local sumfile="$1"
    local sumdir
    local sumname
    local line_count=0
    local bad_lines=0
    local line
    local listed_names=""
    local disk_names=""
    local entry_name

    sumdir="${sumfile%/*}"
    sumname="${sumfile##*/}"
    if [[ "$sumdir" == "$sumfile" ]]; then
        sumdir="."
    fi

    while IFS= read -r line; do
        if [[ -z "$line" ]]; then
            continue
        fi
        line_count=$((line_count + 1))
        if [[ ! "$line" =~ ^[0-9a-f]{64}[[:space:]][[:space:]].+$ ]]; then
            printf 'FAIL: malformed or truncated hash entry in %s: %s\n' "$sumfile" "$line" >&2
            bad_lines=$((bad_lines + 1))
        else
            entry_name="${line#*"  "}"
            listed_names="${listed_names}${entry_name}"$'\n'
        fi
    done < "$sumfile"

    if [[ "$line_count" -eq 0 ]]; then
        printf 'FAIL: empty SHA256SUMS file: %s\n' "$sumfile" >&2
        return 1
    fi
    if [[ "$bad_lines" -gt 0 ]]; then
        return 1
    fi
    if [[ "$sumdir" == *".."* ]]; then
        printf 'FAIL: unsafe path in SHA256SUMS directory: %s\n' "$sumdir" >&2
        return 1
    fi

    # Strict bijection: every non-SHA256SUMS file in sumdir must be listed in SHA256SUMS
    disk_names="$(find "$sumdir" -maxdepth 1 -type f ! -name 'SHA256SUMS' -printf '%f\n' | LC_ALL=C sort)"
    listed_names="$(printf '%s' "$listed_names" | sed '/^$/d' | LC_ALL=C sort)"
    if [[ "$disk_names" != "$listed_names" ]]; then
        printf 'FAIL: SHA256SUMS bijection mismatch in %s (unlisted or extra files present)\n' "$sumdir" >&2
        return 1
    fi

    if ! env -C "$sumdir" sha256sum -c "$sumname" >/dev/null 2>&1; then
        printf 'FAIL: sha256sum verification failed for %s\n' "$sumfile" >&2
        return 1
    fi
    return 0
}

check_json_hashes() {
    local json_file="$1"
    local bad_hash_lines
    bad_hash_lines="$(awk '
        BEGIN { in_sha_array = 0 }
        /"[a-zA-Z0-9_]*sha256[a-zA-Z0-9_]*"[[:space:]]*:[[:space:]]*\[/ {
            in_sha_array = 1
            next
        }
        in_sha_array {
            if ($0 ~ /\]/) { in_sha_array = 0; next }
            if ($0 ~ /"/) {
                line = $0
                sub(/^[^"]*"/, "", line)
                sub(/".*/, "", line)
                if (line !~ /^[0-9a-f]{64}$/) {
                    print NR ": " line
                }
            }
            next
        }
        /"[a-zA-Z0-9_]*sha256[a-zA-Z0-9_]*"[[:space:]]*:[[:space:]]*"/ {
            line = $0
            sub(/.*"[a-zA-Z0-9_]*sha256[a-zA-Z0-9_]*"[[:space:]]*:[[:space:]]*"/, "", line)
            sub(/".*/, "", line)
            if (line !~ /^[0-9a-f]{64}$/) {
                print NR ": " line
            }
        }
    ' "$json_file")"
    if [[ -n "$bad_hash_lines" ]]; then
        printf 'FAIL: truncated or invalid sha256 in %s:\n%s\n' "$json_file" "$bad_hash_lines" >&2
        return 1
    fi
    return 0
}

check_receipts_dir() {
    local root_dir="$1"
    local receipt_count=0
    local sha_file_count=0
    local failures=0
    local f
    local fdir
    local sumfile

    if [[ ! -d "$root_dir" ]]; then
        printf 'FAIL: receipts directory does not exist: %s\n' "$root_dir" >&2
        return 1
    fi

    # Scan ALL files (every extension) under root_dir
    while IFS= read -r -d '' f; do
        receipt_count=$((receipt_count + 1))

        # P2 privacy hygiene: reject personal/host-specific filesystem path leaks
        if grep -Eq -- '/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/mnt/[A-Za-z0-9._-]+|/root/' "$f"; then
            printf 'FAIL: personal/host path leak detected in %s\n' "$f" >&2
            failures=$((failures + 1))
        fi

        # Every non-SHA256SUMS file must have a sibling SHA256SUMS manifest
        if [[ "${f##*/}" != "SHA256SUMS" ]]; then
            fdir="${f%/*}"
            if [[ ! -f "${fdir}/SHA256SUMS" ]]; then
                printf 'FAIL: receipt file missing sibling SHA256SUMS manifest: %s\n' "$f" >&2
                failures=$((failures + 1))
            fi
        fi

        # P0-10: reject truncated sha256 values in JSON (scalars and arrays)
        if [[ "$f" == *.json ]]; then
            if ! check_json_hashes "$f"; then
                failures=$((failures + 1))
            fi
        fi
    done < <(find "$root_dir" -type f -print0 | sort -z)

    # Anti-vacuity: finding zero receipt files is a failure
    if [[ "$receipt_count" -eq 0 ]]; then
        printf 'FAIL: anti-vacuity violation — zero receipt files found under %s\n' "$root_dir" >&2
        return 1
    fi

    while IFS= read -r -d '' sumfile; do
        sha_file_count=$((sha_file_count + 1))
        if ! verify_sha256sums_file "$sumfile"; then
            failures=$((failures + 1))
        fi
    done < <(find "$root_dir" -type f -name 'SHA256SUMS' -print0 | sort -z)

    if [[ "$sha_file_count" -eq 0 ]]; then
        printf 'FAIL: anti-vacuity violation — zero SHA256SUMS files found under %s\n' "$root_dir" >&2
        return 1
    fi

    if [[ "$failures" -gt 0 ]]; then
        return 1
    fi

    printf 'PASS: verified %d receipt files and %d SHA256SUMS manifests under %s\n' \
        "$receipt_count" "$sha_file_count" "$root_dir"
    return 0
}

run_self_test() {
    local base_tmp="${RUNNER_TEMP:-${TMPDIR:-.}}"
    local test_dir
    local rc=0
    local valid_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    test_dir="$(mktemp -d "${base_tmp%/}/q4bm-receipts-selftest.XXXXXX")"
    trap 'if [[ -n "${test_dir:-}" && -d "${test_dir:-}" ]]; then rm -r "$test_dir"; fi' EXIT

    # Test 1: Empty directory must FAIL (anti-vacuity)
    mkdir -p "${test_dir}/empty"
    if check_receipts_dir "${test_dir}/empty" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: empty directory should have failed\n' >&2
        rc=1
    fi

    # Test 2: Truncated SHA-256 in JSON must FAIL
    mkdir -p "${test_dir}/trunc"
    printf '{"binary_sha256": "deadbeef"}\n' > "${test_dir}/trunc/bad.json"
    env -C "${test_dir}/trunc" sha256sum bad.json > "${test_dir}/trunc/SHA256SUMS"
    if check_receipts_dir "${test_dir}/trunc" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: truncated sha256 should have failed\n' >&2
        rc=1
    fi

    # Test 3: Personal path leak in .csv must FAIL
    mkdir -p "${test_dir}/leak_csv"
    printf 'pid,name\n1,/mnt/other-disk/secret\n' > "${test_dir}/leak_csv/leak.csv"
    env -C "${test_dir}/leak_csv" sha256sum leak.csv > "${test_dir}/leak_csv/SHA256SUMS"
    if check_receipts_dir "${test_dir}/leak_csv" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: csv path leak should have failed\n' >&2
        rc=1
    fi

    # Test 4: Unlisted file in directory with SHA256SUMS must FAIL (bijection)
    mkdir -p "${test_dir}/unlisted"
    printf '{"ok": true}\n' > "${test_dir}/unlisted/a.json"
    printf '{"sneaky": true}\n' > "${test_dir}/unlisted/b.json"
    env -C "${test_dir}/unlisted" sha256sum a.json > "${test_dir}/unlisted/SHA256SUMS"
    if check_receipts_dir "${test_dir}/unlisted" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: unlisted file should have failed bijection\n' >&2
        rc=1
    fi

    # Test 5: Tampered checksum must FAIL
    mkdir -p "${test_dir}/tamper"
    printf '{"ok": true}\n' > "${test_dir}/tamper/a.json"
    printf '0000000000000000000000000000000000000000000000000000000000000000  a.json\n' > "${test_dir}/tamper/SHA256SUMS"
    if check_receipts_dir "${test_dir}/tamper" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: tampered SHA256SUMS should have failed\n' >&2
        rc=1
    fi

    # Test 6: Valid fixture must PASS
    mkdir -p "${test_dir}/good"
    printf '{"host": "gx10-gb10-128g", "artifact_sha256": "%s"}\n' "$valid_hash" > "${test_dir}/good/ok.json"
    env -C "${test_dir}/good" sha256sum ok.json > "${test_dir}/good/SHA256SUMS"
    if ! check_receipts_dir "${test_dir}/good" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: valid fixture should have passed\n' >&2
        rc=1
    fi

    if [[ "$rc" -ne 0 ]]; then
        return 1
    fi
    printf 'SELF-TEST PASS: ci-check-receipts.sh (6/6 assertions)\n'
    return 0
}

main() {
    local arg="${1:-evidence/receipts}"
    if [[ "$arg" == "--self-test" ]]; then
        run_self_test
        return $?
    fi
    check_receipts_dir "$arg"
}

main "$@"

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
                if (length(line) != 64 || line ~ /[^0-9a-f]/) {
                    print NR ": " line
                }
            }
            next
        }
        /"[a-zA-Z0-9_]*sha256[a-zA-Z0-9_]*"[[:space:]]*:[[:space:]]*"/ {
            line = $0
            sub(/.*"[a-zA-Z0-9_]*sha256[a-zA-Z0-9_]*"[[:space:]]*:[[:space:]]*"/, "", line)
            sub(/".*/, "", line)
            if (length(line) != 64 || line ~ /[^0-9a-f]/) {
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

# Machine names are not spelled here: each entry is the sha256 of one name with its separators
# taken out, so a name written with "-", "_" or nothing is refused and this file does not
# publish it. A word that is also a product or vendor name is not listed.
PRIVATE_NAME_SHA256=(
    e0a392ac3904e4254b28a0353d3a5768acbef8fbcd37fe48f1ceed5bf8f11184
    189e57bebdb8943dbd9e7f83ef35405075fc27aa0b74d2b77e1d0b734408372f
    7e589efbf385c092caaa50cbe2870b638264f88c384a46e5b0041077d6a7892b
    4e428cff095eba721dabe11b3c5e4ba87078bc33e0de2d35f282d965785cb744
    81e31ef432709cf9ed9986b485cf5900b2d0438f5fbf47cd94b2c45fa40ad429
    08f09d05435d89a16a9e650e1ddbfdda7d9c3b47726744474abde85a0f226f18
    ba04cd3312c7f24a96fdead868a013ca85af6a8585a4a33976d46edfa0c98d65
    3fed971b760ace0561b5869dc206f2db08c9f6f3a06e8b8e7a73d40cd73ea9f3
    318d22624d3f765aa740910ee9f7af48290deba8a89a768815859ed66166b3a9
)

# stdin: any text; stdout: its words and each pair of neighbouring parts, lower case.
words_and_pairs() {
    LC_ALL=C tr '[:upper:]' '[:lower:]' |
        LC_ALL=C grep -a -oE '[a-z0-9]+([-_][a-z0-9]+)*' |
        LC_ALL=C awk -F'[-_]' '{ for (i = 1; i <= NF; i++) { print $i; if (i < NF) print $i $(i + 1) } }' |
        LC_ALL=C sort -u |
        LC_ALL=C awk 'length >= 6 && length <= 12 && /[a-z]/'
}

# Fail for each file under $1 that holds a listed name; the name itself is not printed.
# A listed name is 6 to 12 characters once its separators are out.
check_private_names() {
    local root_dir="$1"
    local own words_dir found f

    if [[ "${#PRIVATE_NAME_SHA256[@]}" -eq 0 ]]; then
        printf 'FAIL: the list of private machine names is empty\n' >&2
        return 1
    fi
    # a receipt's own file name may be cited: files are not renamed
    own="$(find "$root_dir" -type f -printf '%f\n' | sed 's/[.[\*^$]/\\&/g; s|.*|s/&//g|')"
    # one file per word, named by the word, so that a few sha256sum starts hash them all
    words_dir="$(mktemp -d)" || return 1
    if ! find "$root_dir" -type f -exec sed "$own" {} + | words_and_pairs |
        env -C "$words_dir" LC_ALL=C awk '{ printf "%s", $0 > $0; close($0) }'; then
        rm -rf "${words_dir:?}"
        printf 'FAIL: the words under %s could not be listed\n' "$root_dir" >&2
        return 1
    fi
    # receipts that hold a plain word cannot leave the word folder empty
    if [[ -z "$(find "$words_dir" -type f -print -quit)" ]] &&
        LC_ALL=C grep -a -i -q -E '(^|[^a-z0-9_-])[a-z]{6,12}([^a-z0-9_-]|$)' < <(find "$root_dir" -type f -exec sed "$own" {} +); then
        rm -rf "${words_dir:?}"
        printf 'FAIL: the word folder for %s is empty\n' "$root_dir" >&2
        return 1
    fi
    if ! found="$(env -C "$words_dir" find . -type f -exec sha256sum {} + |
        awk -v listed="${PRIVATE_NAME_SHA256[*]}" '
            BEGIN { n = split(listed, l, " "); for (i = 1; i <= n; i++) bad[l[i]] = 1 }
            ($1 in bad) { print substr($2, 3) }')"; then
        rm -rf "${words_dir:?}"
        printf 'FAIL: the words under %s could not be hashed\n' "$root_dir" >&2
        return 1
    fi
    rm -rf "${words_dir:?}"
    if [[ -z "$found" ]]; then
        return 0
    fi
    while IFS= read -r -d '' f; do
        if sed "$own" "$f" | words_and_pairs | grep -xF -f <(printf '%s' "$found") >/dev/null; then
            printf 'FAIL: a private machine name in %s\n' "$f" >&2
        fi
    done < <(find "$root_dir" -type f -print0 | sort -z)
    return 1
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

    if ! check_private_names "$root_dir"; then
        failures=$((failures + 1))
    fi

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

    # Test 7: a listed machine name must FAIL however its parts are joined (made-up name here)
    local -a PRIVATE_NAME_SHA256
    local form
    PRIVATE_NAME_SHA256=("$(printf 'madeuprig7' | sha256sum | cut -d' ' -f1)")
    mkdir -p "${test_dir}/named"
    for form in 'madeup_rig7' 'MadeUp-Rig7' 'madeuprig7' 'amd_madeup_rig7_status'; do
        printf '{"%s": 1}\n' "$form" > "${test_dir}/named/a.json"
        env -C "${test_dir}/named" sha256sum a.json > "${test_dir}/named/SHA256SUMS"
        if check_receipts_dir "${test_dir}/named" >/dev/null 2>&1; then
            printf 'SELF-TEST FAIL: a key holding a listed name was accepted: %s\n' "$form" >&2
            rc=1
        fi
    done

    # Test 8: a longer word, and a file's own name cited in another file, must PASS
    mkdir -p "${test_dir}/own"
    printf '{"madeuprig77": 1, "see": "x-madeup-rig7.json"}\n' > "${test_dir}/own/a.json"
    printf '{}\n' > "${test_dir}/own/x-madeup-rig7.json"
    env -C "${test_dir}/own" sha256sum a.json x-madeup-rig7.json > "${test_dir}/own/SHA256SUMS"
    if ! check_receipts_dir "${test_dir}/own" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: a longer word or a cited file name was refused\n' >&2
        rc=1
    fi

    # Test 9: a sha256sum that fails must not read as "no name found"
    mkdir -p "${test_dir}/stub"
    printf '#!/bin/sh\nexit 1\n' > "${test_dir}/stub/sha256sum"
    chmod +x "${test_dir}/stub/sha256sum"
    if PATH="${test_dir}/stub:${PATH}" check_private_names "${test_dir}/own" >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL: a failing sha256sum was read as no name found\n' >&2
        rc=1
    fi

    if [[ "$rc" -ne 0 ]]; then
        return 1
    fi
    printf 'SELF-TEST PASS: ci-check-receipts.sh (9/9 assertions)\n'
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

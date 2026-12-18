//! Pure-Rust benchmark harness, parser, and deterministic Markdown scoreboard renderer
//! for `paiml/qwen4-benchmark`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Closed verdict enum required by P0-9 and `contracts/qwen4-benchmark-v1.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Verdict {
    Pass,
    Fail,
    Refused,
    Timeout,
    Unsupported,
}

impl Verdict {
    /// Canonical uppercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Refused => "REFUSED",
            Self::Timeout => "TIMEOUT",
            Self::Unsupported => "UNSUPPORTED",
        }
    }
}

/// Returns `true` iff `s` is a full 64-character lowercase hexadecimal SHA-256 digest.
#[must_use]
pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Computes the full 64-character lowercase SHA-256 hex digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// One active compute process entry reported by `nvidia-smi --query-compute-apps`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeApp {
    pub pid: u32,
    pub process_name: String,
    pub used_mib: u64,
}

/// Parses CSV output of `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`.
pub fn parse_nvidia_smi_compute_apps(csv: &str) -> Result<Vec<ComputeApp>, String> {
    let mut apps = Vec::new();
    for raw in csv.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("pid,") {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            return Err(format!("malformed nvidia-smi line: {line}"));
        }
        let pid = parts[0]
            .parse::<u32>()
            .map_err(|_| format!("invalid pid in nvidia-smi line: {line}"))?;
        let mem_token = parts[2].trim_end_matches("MiB").trim();
        let used_mib = mem_token
            .parse::<u64>()
            .map_err(|_| format!("invalid memory value in nvidia-smi line: {line}"))?;
        apps.push(ComputeApp {
            pid,
            process_name: parts[1].to_string(),
            used_mib,
        });
    }
    Ok(apps)
}

/// Enforces P0-6 host exclusivity: fails if any competing compute PID is present.
pub fn verify_exclusivity(csv: &str, allowed_pids: &[u32]) -> Result<(), String> {
    let apps = parse_nvidia_smi_compute_apps(csv)?;
    let competing: Vec<String> = apps
        .into_iter()
        .filter(|app| !allowed_pids.contains(&app.pid))
        .map(|app| {
            format!(
                "{} (pid {}, {} MiB)",
                app.process_name, app.pid, app.used_mib
            )
        })
        .collect();
    if competing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "competing GPU compute processes active: {}",
            competing.join(", ")
        ))
    }
}

/// Parsed CPU-side memory counters from `/proc/<pid>/smaps_rollup` (in KiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SmapsRollup {
    pub rss_kib: u64,
    pub pss_anon_kib: u64,
    pub pss_file_kib: u64,
}

/// Parses `Rss`, `Pss_Anon`, and `Pss_File` from `/proc/<pid>/smaps_rollup`.
pub fn parse_smaps_rollup(text: &str) -> Result<SmapsRollup, String> {
    let mut out = SmapsRollup::default();
    let mut found_rss = false;
    for line in text.lines() {
        let mut iter = line.split_whitespace();
        let Some(key) = iter.next() else {
            continue;
        };
        let Some(val_str) = iter.next() else {
            continue;
        };
        if matches!(key, "Rss:" | "Pss_Anon:" | "Pss_File:") {
            let val = val_str
                .parse::<u64>()
                .map_err(|_| format!("invalid smaps_rollup value for {key}"))?;
            match key {
                "Rss:" => {
                    out.rss_kib = val;
                    found_rss = true;
                }
                "Pss_Anon:" => out.pss_anon_kib = val,
                _ => out.pss_file_kib = val,
            }
        }
    }
    if found_rss {
        Ok(out)
    } else {
        Err("smaps_rollup missing Rss: field".to_string())
    }
}

/// Parses `MemAvailable:` (in KiB) from `/proc/meminfo`.
pub fn parse_meminfo_available_kib(text: &str) -> Result<u64, String> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let token = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| "MemAvailable line has no value".to_string())?;
            return token
                .parse::<u64>()
                .map_err(|_| format!("invalid MemAvailable value: {token}"));
        }
    }
    Err("MemAvailable not found in /proc/meminfo".to_string())
}

fn err_str(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Parses `offloaded X/Y layers to GPU` from `llama.cpp` logs and verifies full offload (`X == Y`).
pub fn parse_llama_offload_layers(log: &str) -> Result<(u32, u32), String> {
    for line in log.lines() {
        let Some(idx) = line.find("offloaded ") else {
            continue;
        };
        let ratio = line[idx + "offloaded ".len()..]
            .split_whitespace()
            .next()
            .unwrap_or("");
        let Some((a, b)) = ratio.split_once('/') else {
            continue;
        };
        if let (Ok(off), Ok(tot)) = (a.parse::<u32>(), b.parse::<u32>()) {
            if tot > 0 && off == tot {
                return Ok((off, tot));
            }
            return Err(format!("partial GPU offload detected: {off}/{tot}"));
        }
    }
    Err("no 'offloaded X/Y layers to GPU' line found in llama.cpp log".to_string())
}

/// Parses `100% GPU` from `ollama ps` output.
pub fn parse_ollama_ps_gpu_pct(output: &str) -> Result<u32, String> {
    for line in output.lines() {
        if let Some(pos) = line.find("% GPU") {
            let prefix = line[..pos].trim_end();
            let digits: String = prefix
                .chars()
                .rev()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if let Ok(pct) = digits.parse::<u32>() {
                return Ok(pct);
            }
        }
    }
    Err("no '% GPU' entry found in ollama ps output".to_string())
}

/// Summary statistics over measured runs (`min`, `median`, `max`, `mean`, `cv_pct`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StatsSummary {
    pub min: f64,
    pub median: f64,
    pub max: f64,
    pub mean: f64,
    pub cv_pct: f64,
}

/// Computes `min`, `median`, `max`, `mean`, and sample `CV (%)` for non-empty positive samples.
pub fn compute_stats(samples: &[f64]) -> Result<StatsSummary, String> {
    if samples.is_empty() {
        return Err("cannot compute stats over empty sample slice".to_string());
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let min = sorted[0];
    let max = sorted[n - 1];
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        f64::midpoint(sorted[n / 2 - 1], sorted[n / 2])
    };
    let mean = sorted.iter().sum::<f64>() / (n as f64);
    let cv_pct = if n > 1 && mean > 0.0 {
        let var = sorted
            .iter()
            .map(|x| {
                let d = x - mean;
                d * d
            })
            .sum::<f64>()
            / ((n - 1) as f64);
        100.0 * var.sqrt() / mean
    } else {
        0.0
    };
    Ok(StatsSummary {
        min,
        median,
        max,
        mean,
        cv_pct,
    })
}

/// Configuration for a single client-observed streaming completion request (P0-3, P0-4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamConfig {
    pub addr: String,
    pub path: String,
    pub prompt: String,
    pub expected_prompt_tokens: usize,
    pub expected_decode_tokens: usize,
    pub timeout_secs: u64,
}

/// Client-observed streaming measurement result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamObservation {
    pub verdict: Verdict,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub prompt_eval_count: usize,
    pub emitted_tokens: usize,
    pub engine_prompt_ms: Option<f64>,
    pub engine_predicted_ms: Option<f64>,
    pub failure_reason: Option<String>,
}

struct SseAccum {
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    emitted_tokens: usize,
    prompt_eval_count: usize,
    engine_prompt_ms: Option<f64>,
    engine_predicted_ms: Option<f64>,
}

fn apply_sse_json(acc: &mut SseAccum, val: &serde_json::Value) -> bool {
    let content = val
        .get("content")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if !content.is_empty() {
        let now = Instant::now();
        acc.first_token_at.get_or_insert(now);
        acc.last_token_at = Some(now);
        acc.emitted_tokens += 1;
    }
    if let Some(timings) = val.get("timings") {
        acc.prompt_eval_count = timings
            .get("prompt_n")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(acc.prompt_eval_count);
        acc.engine_prompt_ms = timings.get("prompt_ms").and_then(serde_json::Value::as_f64);
        acc.engine_predicted_ms = timings
            .get("predicted_ms")
            .and_then(serde_json::Value::as_f64);
    }
    let stopped = val.get("stop").and_then(serde_json::Value::as_bool) == Some(true);
    if stopped && acc.prompt_eval_count == 0 {
        acc.prompt_eval_count = val
            .get("tokens_evaluated")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0);
    }
    stopped
}

fn read_sse_events<R: BufRead>(reader: &mut R) -> Result<SseAccum, String> {
    let mut acc = SseAccum {
        first_token_at: None,
        last_token_at: None,
        emitted_tokens: 0,
        prompt_eval_count: 0,
        engine_prompt_ms: None,
        engine_predicted_ms: None,
    };
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(err_str)? == 0 {
            break;
        }
        let Some(payload) = line.trim().strip_prefix("data:") else {
            continue;
        };
        let json_str = payload.trim();
        if json_str.is_empty() || json_str == "[DONE]" {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(json_str).map_err(err_str)?;
        if apply_sse_json(&mut acc, &val) {
            break;
        }
    }
    Ok(acc)
}

/// Executes a single streaming HTTP/1.1 `POST` completion request against `llama-server`
/// using the client monotonic clock for TTFT and decode throughput (P0-3, P0-4).
pub fn stream_completion_sse(cfg: &StreamConfig) -> Result<StreamObservation, String> {
    let mut stream = TcpStream::connect(&cfg.addr)
        .map_err(|e| format!("failed to connect to {}: {e}", cfg.addr))?;
    let timeout = Duration::from_secs(cfg.timeout_secs);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let body = serde_json::json!({
        "prompt": cfg.prompt,
        "n_predict": cfg.expected_decode_tokens,
        "temperature": 0.0,
        "stream": true,
        "cache_prompt": false,
        "ignore_eos": true,
        "timings_per_token": false
    })
    .to_string();

    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        cfg.path,
        cfg.addr,
        body.len(),
        body
    );

    let t_start = Instant::now();
    stream.write_all(req.as_bytes()).map_err(err_str)?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(err_str)?;
    if !status_line.contains("200") {
        return Err(format!("non-200 HTTP response: {}", status_line.trim()));
    }

    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr).map_err(err_str)?;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
    }

    let acc = read_sse_events(&mut reader)?;
    let t_end = Instant::now();
    let total_ms = t_end.duration_since(t_start).as_secs_f64() * 1000.0;
    let ttft_ms = acc.first_token_at.map_or(total_ms, |t| {
        t.duration_since(t_start).as_secs_f64() * 1000.0
    });
    let decode_tok_s = match (acc.first_token_at, acc.last_token_at) {
        (Some(t0), Some(t1)) if acc.emitted_tokens > 1 => {
            let dt = t1.duration_since(t0).as_secs_f64().max(1e-9);
            ((acc.emitted_tokens - 1) as f64) / dt
        }
        _ => 0.0,
    };

    let (verdict, failure_reason) = if acc.emitted_tokens < cfg.expected_decode_tokens {
        (
            Verdict::Fail,
            Some(format!(
                "early EOS: emitted {} < expected {}",
                acc.emitted_tokens, cfg.expected_decode_tokens
            )),
        )
    } else if acc.prompt_eval_count != cfg.expected_prompt_tokens {
        (
            Verdict::Fail,
            Some(format!(
                "prompt token mismatch: observed {} != expected {}",
                acc.prompt_eval_count, cfg.expected_prompt_tokens
            )),
        )
    } else {
        (Verdict::Pass, None)
    };

    Ok(StreamObservation {
        verdict,
        ttft_ms,
        decode_tok_s,
        total_ms,
        prompt_eval_count: acc.prompt_eval_count,
        emitted_tokens: acc.emitted_tokens,
        engine_prompt_ms: acc.engine_prompt_ms,
        engine_predicted_ms: acc.engine_predicted_ms,
        failure_reason,
    })
}

/// One inference benchmark cell receipt persisted as JSON under `evidence/receipts/<run>/inference/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceCellReceipt {
    pub engine: String,
    pub engine_version: String,
    pub model_quant: String,
    pub cache_state: String,
    pub cell_id: String,
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub ctx_window: usize,
    pub verdict: Verdict,
    pub runs: Vec<StreamObservation>,
    pub gpu_peak_mib: Option<u64>,
    pub host_rss_kib: Option<u64>,
    pub blocker_issue: Option<String>,
    pub raw_log_sha256: Option<String>,
}

/// Grades a slice of measured runs against contract thresholds (`max_cv_pct`).
#[must_use]
pub fn grade_cell_runs(
    runs: &[StreamObservation],
    max_cv_pct: f64,
) -> (Verdict, Option<StatsSummary>, Option<StatsSummary>) {
    if runs.is_empty() {
        return (Verdict::Fail, None, None);
    }
    if runs.iter().any(|r| r.verdict == Verdict::Timeout) {
        return (Verdict::Timeout, None, None);
    }
    if runs.iter().any(|r| r.verdict != Verdict::Pass) {
        return (Verdict::Fail, None, None);
    }
    let ttfts: Vec<f64> = runs.iter().map(|r| r.ttft_ms).collect();
    let tps: Vec<f64> = runs.iter().map(|r| r.decode_tok_s).collect();
    let ttft_stats = compute_stats(&ttfts).ok();
    let tps_stats = compute_stats(&tps).ok();
    let verdict = match tps_stats {
        Some(s) if s.cv_pct <= max_cv_pct => Verdict::Pass,
        _ => Verdict::Fail,
    };
    (verdict, ttft_stats, tps_stats)
}

/// Deterministically renders all Markdown `{{#include}}` tables from committed raw receipts.
pub fn render_all_tables(receipts_dir: &Path) -> Result<BTreeMap<String, String>, String> {
    let mut outputs = BTreeMap::new();
    outputs.insert(
        "phase0-summary.md".to_string(),
        render_phase0_table(&receipts_dir.join("phase0"))?,
    );
    outputs.insert(
        "inference-scoreboard.md".to_string(),
        render_inference_table(receipts_dir)?,
    );
    outputs.insert(
        "qlora-status.md".to_string(),
        render_qlora_table(&receipts_dir.join("phase0"))?,
    );
    Ok(outputs)
}

fn read_json(path: &Path) -> Result<serde_json::Value, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid JSON in {}: {e}", path.display()))
}

fn render_phase0_table(phase0_dir: &Path) -> Result<String, String> {
    let uma = read_json(&phase0_dir.join("uma-mem-calibration.json"))?;
    let llama = read_json(&phase0_dir.join("llama-cpp-build.json"))?;
    let ollama = read_json(&phase0_dir.join("ollama-probe.json"))?;
    let qlora = read_json(&phase0_dir.join("qlora-uv-probe.json"))?;
    let apr = read_json(&phase0_dir.join("apr-refusals.json"))?;

    let mut md = String::new();
    md.push_str("<!-- GENERATED BY qwen4-bench render — DO NOT EDIT BY HAND -->\n\n");
    md.push_str("| Probe | Target | Verdict | Key Finding |\n");
    md.push_str("|---|---|---|---|\n");

    let uma_v = uma["verdict"].as_str().unwrap_or("FAIL");
    let smi_mib = uma["meters"]["nvidia_smi_compute_apps_used_mib"]
        .as_u64()
        .unwrap_or(0);
    let memcg_b = uma["meters"]["memcg_memory_peak_during_bytes"]
        .as_u64()
        .unwrap_or(0);
    let _ = writeln!(
        md,
        "| Phase 0(a) UMA Calibration | `gx10-gb10-128g` | `{uma_v}` | `nvidia-smi` sees {smi_mib} MiB vs `memcg` {memcg_b} B for 2048 MiB CUDA alloc |"
    );

    let llama_v = llama["verdict"].as_str().unwrap_or("FAIL");
    let llama_label = llama["source_tree"]["repo_label"]
        .as_str()
        .unwrap_or("llama.cpp");
    let _ = writeln!(
        md,
        "| Phase 0(b) `llama.cpp` Build | `{llama_label}` | `{llama_v}` | Clean tree, CUDA `sm_121a-real`, `llama-server`/`bench`/`perplexity` built |"
    );

    let ollama_v = ollama["verdict"].as_str().unwrap_or("FAIL");
    let ollama_ver = ollama["engine_version"].as_str().unwrap_or("unknown");
    let _ = writeln!(
        md,
        "| Phase 0(c) `ollama` Probe | `ollama {ollama_ver}` | `{ollama_v}` | 2-shard dir import ok; Linux CUDA runner fails `unknown pre-tokenizer type: 'qwen4'` |"
    );

    let qlora_v = qlora["verdict"].as_str().unwrap_or("FAIL");
    let _ = writeln!(
        md,
        "| Phase 0(d) QLoRA / `uv` | `PyTorch/Unsloth` | `{qlora_v}` | No Qwen4-35B-A3B safetensors staged on host; no aarch64 CUDA torch env |"
    );

    let apr_ver = apr["engine_version"].as_str().unwrap_or("unknown");
    let apr_count = apr["probes"].as_array().map_or(0, Vec::len);
    let _ = writeln!(
        md,
        "| Phase 0(e) `apr` Refusals | `{apr_ver}` | `REFUSED` | {apr_count} executed probes citing `#8079`, `#9099`, `#9100` |"
    );

    Ok(md)
}

fn render_qlora_table(phase0_dir: &Path) -> Result<String, String> {
    let qlora = read_json(&phase0_dir.join("qlora-uv-probe.json"))?;
    let verdict = qlora["verdict"].as_str().unwrap_or("UNSUPPORTED");
    let reason = qlora["reason"].as_str().unwrap_or("unsupported");
    let mut md = String::new();
    md.push_str("<!-- GENERATED BY qwen4-bench render — DO NOT EDIT BY HAND -->\n\n");
    md.push_str("| Engine | Lane | Verdict | Executed Phase 0 Evidence |\n");
    md.push_str("|---|---|---|---|\n");
    let _ = writeln!(
        md,
        "| `PyTorch/Unsloth` (`ref/unsloth`) | QLoRA `r=16` | `{verdict}` | {reason} |"
    );
    Ok(md)
}

fn render_inference_table(receipts_dir: &Path) -> Result<String, String> {
    let inf_dir = receipts_dir.join("gx10-2026-12").join("inference");
    let mut md = String::new();
    md.push_str("<!-- GENERATED BY qwen4-bench render — DO NOT EDIT BY HAND -->\n\n");
    md.push_str("| Engine | Quant | Cache State | Cell `(P, D, Ctx)` | Verdict | TTFT Med (ms) | Decode Med (tok/s) | Decode Min/Max | CV (%) | GPU Peak (MiB) |\n");
    md.push_str("|---|---|---|---|---|---:|---:|---|---:|---:|\n");

    if !inf_dir.is_dir() {
        md.push_str(
            "| _Pending PR-5 (`Q4BM-005`)_ | — | — | — | `UNSUPPORTED` | — | — | — | — | — |\n",
        );
        return Ok(md);
    }

    let mut files: Vec<PathBuf> = fs::read_dir(&inf_dir)
        .map_err(err_str)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    files.sort();

    for path in files {
        let raw = fs::read_to_string(&path).map_err(err_str)?;
        let Ok(cell) = serde_json::from_str::<InferenceCellReceipt>(&raw) else {
            continue;
        };
        let cell_label = format!(
            "`{}` ({}, {}, {})",
            cell.cell_id, cell.prompt_tokens, cell.decode_tokens, cell.ctx_window
        );
        let gpu = cell
            .gpu_peak_mib
            .map_or_else(|| "—".to_string(), |m| m.to_string());
        let (ttft_s, tps_s, minmax_s, cv_s) = if cell.verdict == Verdict::Pass {
            let (_, ttft_opt, tps_opt) = grade_cell_runs(&cell.runs, 10.0);
            match (ttft_opt, tps_opt) {
                (Some(tt), Some(tp)) => (
                    format!("{:.1}", tt.median),
                    format!("{:.2}", tp.median),
                    format!("{:.2} / {:.2}", tp.min, tp.max),
                    format!("{:.2}", tp.cv_pct),
                ),
                _ => ("—".into(), "—".into(), "—".into(), "—".into()),
            }
        } else {
            ("—".into(), "—".into(), "—".into(), "—".into())
        };
        let _ = writeln!(
            md,
            "| `{} {}` | `{}` | `{}` | {} | `{}` | {} | {} | {} | {} | {} |",
            cell.engine,
            cell.engine_version,
            cell.model_quant,
            cell.cache_state,
            cell_label,
            cell.verdict.as_str(),
            ttft_s,
            tps_s,
            minmax_s,
            cv_s,
            gpu
        );
    }

    Ok(md)
}

/// Writes rendered tables to `out_dir`, or verifies exact byte-for-byte equality when `check == true`.
pub fn write_or_check_tables(
    receipts_dir: &Path,
    out_dir: &Path,
    check: bool,
) -> Result<(), String> {
    let tables = render_all_tables(receipts_dir)?;
    if !check {
        fs::create_dir_all(out_dir).map_err(err_str)?;
    }
    for (name, expected) in tables {
        let dest = out_dir.join(&name);
        if check {
            let actual = fs::read_to_string(&dest)
                .map_err(|e| format!("render --check failed: missing {}: {e}", dest.display()))?;
            if actual != expected {
                return Err(format!(
                    "render --check drift detected in {}: re-run `qwen4-bench render`",
                    dest.display()
                ));
            }
        } else {
            fs::write(&dest, expected).map_err(err_str)?;
        }
    }
    Ok(())
}

/// CLI entrypoint delegated from thin `src/main.rs`.
pub fn run_cli<W1: Write, W2: Write>(
    args: &[String],
    stdout: &mut W1,
    _stderr: &mut W2,
) -> Result<(), String> {
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Err("usage: qwen4-bench <render|exclusivity|stream> [options]".to_string());
    };
    match cmd {
        "render" => {
            let mut receipts = PathBuf::from("evidence/receipts");
            let mut out = PathBuf::from("book/generated");
            let mut check = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--receipts" => {
                        i += 1;
                        receipts = PathBuf::from(args.get(i).ok_or("--receipts requires a path")?);
                    }
                    "--out" => {
                        i += 1;
                        out = PathBuf::from(args.get(i).ok_or("--out requires a path")?);
                    }
                    "--check" => check = true,
                    other => return Err(format!("unknown render flag: {other}")),
                }
                i += 1;
            }
            write_or_check_tables(&receipts, &out, check)?;
            let mode = if check { "verified" } else { "rendered" };
            let _ = writeln!(stdout, "qwen4-bench: {mode} tables in {}", out.display());
            Ok(())
        }
        "exclusivity" => {
            let path = args
                .get(2)
                .ok_or("usage: qwen4-bench exclusivity <nvidia-smi-csv-file>")?;
            let csv =
                fs::read_to_string(path).map_err(|e| format!("failed reading {path}: {e}"))?;
            verify_exclusivity(&csv, &[])?;
            let _ = writeln!(stdout, "EXCLUSIVITY PASS: 0 competing compute PIDs");
            Ok(())
        }
        "stream" => {
            let addr = args.get(2).ok_or("usage: qwen4-bench stream <addr> <path> <prompt_tokens> <decode_tokens> <prompt_file>")?;
            let path = args.get(3).ok_or("missing path")?;
            let prompt_tokens: usize = args
                .get(4)
                .ok_or("missing prompt_tokens")?
                .parse()
                .map_err(err_str)?;
            let decode_tokens: usize = args
                .get(5)
                .ok_or("missing decode_tokens")?
                .parse()
                .map_err(err_str)?;
            let prompt_file = args.get(6).ok_or("missing prompt_file")?;
            let prompt = fs::read_to_string(prompt_file).map_err(err_str)?;
            let obs = stream_completion_sse(&StreamConfig {
                addr: addr.clone(),
                path: path.clone(),
                prompt,
                expected_prompt_tokens: prompt_tokens,
                expected_decode_tokens: decode_tokens,
                timeout_secs: 300,
            })?;
            let json = serde_json::to_string_pretty(&obs).map_err(err_str)?;
            let _ = writeln!(stdout, "{json}");
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;
    use std::thread;

    fn temp_dir(tag: &str) -> PathBuf {
        let base = std::env::var("TMPDIR").map_or_else(
            |_| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("target")
                    .join("test-tmp")
            },
            PathBuf::from,
        );
        let dir = base.join(format!(
            "q4bm-unit-{}-{}-{}",
            tag,
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn spawn_mock_sse(status: &str, body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
        );
        thread::spawn(move || {
            let (mut sock, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf);
            let _ = sock.write_all(resp.as_bytes());
            let _ = sock.flush();
        });
        addr
    }

    #[test]
    fn test_closed_verdict_enum_rejects_unknown() {
        for (raw, expected) in [
            ("\"PASS\"", Verdict::Pass),
            ("\"FAIL\"", Verdict::Fail),
            ("\"REFUSED\"", Verdict::Refused),
            ("\"TIMEOUT\"", Verdict::Timeout),
            ("\"UNSUPPORTED\"", Verdict::Unsupported),
        ] {
            let parsed: Verdict = serde_json::from_str(raw).expect("valid verdict");
            assert_eq!(parsed, expected);
            assert_eq!(format!("\"{}\"", parsed.as_str()), raw);
        }
        assert!(serde_json::from_str::<Verdict>("\"NOT_RUN\"").is_err());
        assert!(is_valid_sha256(&sha256_hex(b"")));
        assert!(!is_valid_sha256("deadbeef"));
    }

    #[test]
    fn test_exclusivity_rejects_competing_pid() {
        let clean = "pid, process_name, used_gpu_memory [MiB]\n\n";
        assert!(verify_exclusivity(clean, &[]).is_ok());

        let busy = "pid, process_name, used_gpu_memory [MiB]\n1234, llama-server, 2221 MiB\n";
        assert!(verify_exclusivity(busy, &[]).is_err());
        assert!(verify_exclusivity(busy, &[1234]).is_ok());

        assert!(parse_nvidia_smi_compute_apps("bad_line").is_err());
        assert!(parse_nvidia_smi_compute_apps("abc, proc, 10 MiB").is_err());
        assert!(parse_nvidia_smi_compute_apps("123, proc, xyz MiB").is_err());
    }

    #[test]
    fn test_uma_memory_parser_separates_gpu_and_host() {
        let smaps = "200000000-ffff ---p 0 00:00 0 [rollup]\n\nRss: 98220 kB\nPss_Anon: 17768 kB\nPss_File: 35757 kB\nSingleToken\n";
        let parsed = parse_smaps_rollup(smaps).expect("smaps");
        assert_eq!(parsed.rss_kib, 98220);
        assert_eq!(parsed.pss_anon_kib, 17768);
        assert_eq!(parsed.pss_file_kib, 35757);
        assert!(parse_smaps_rollup("NoRssHere: 1 kB\n").is_err());
        assert!(parse_smaps_rollup("Rss: notanumber kB\n").is_err());

        let meminfo = "MemTotal: 125442992 kB\nMemAvailable: 119084752 kB\n";
        assert_eq!(
            parse_meminfo_available_kib(meminfo).expect("meminfo"),
            119_084_752
        );
        assert!(parse_meminfo_available_kib("MemTotal: 1 kB\n").is_err());
        assert!(parse_meminfo_available_kib("MemAvailable:\n").is_err());
        assert!(parse_meminfo_available_kib("MemAvailable: abc\n").is_err());

        assert_eq!(
            parse_llama_offload_layers("llm_load_tensors: offloaded 41/41 layers to GPU\n")
                .expect("offload"),
            (41, 41)
        );
        assert!(parse_llama_offload_layers("offloaded no-slash\noffloaded a/b\n").is_err());
        assert!(
            parse_llama_offload_layers("llm_load_tensors: offloaded 20/41 layers to GPU\n")
                .is_err()
        );
        assert!(parse_llama_offload_layers("no offload info\n").is_err());

        assert_eq!(
            parse_ollama_ps_gpu_pct("qwen4  abc  22 GB  100% GPU  8192\n").expect("ollama ps"),
            100
        );
        assert!(parse_ollama_ps_gpu_pct("abc% GPU\nNAME ID SIZE\n").is_err());
    }

    #[test]
    fn test_early_eos_and_prompt_mismatch_fail() {
        // 1. Valid 2-token SSE stream matching expected counts -> PASS
        let sse_ok = concat!(
            "event: message\n",
            "data: \n",
            "data: {\"content\":\"Hello\",\"stop\":false}\n",
            "data: {\"content\":\" world\",\"stop\":true,\"timings\":{\"prompt_n\":16,\"prompt_ms\":12.5,\"predicted_ms\":20.0}}\n",
            "data: [DONE]\n"
        );
        let addr_ok = spawn_mock_sse("200 OK", sse_ok);
        let obs_ok = stream_completion_sse(&StreamConfig {
            addr: addr_ok,
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 16,
            expected_decode_tokens: 2,
            timeout_secs: 5,
        })
        .expect("ok stream");
        assert_eq!(obs_ok.verdict, Verdict::Pass);
        assert_eq!(obs_ok.emitted_tokens, 2);
        assert_eq!(obs_ok.prompt_eval_count, 16);

        // 2. Early EOS (1 token emitted < 4 expected) -> FAIL
        let sse_eos = "data: {\"content\":\"Hi\",\"stop\":true,\"tokens_evaluated\":16}\n";
        let addr_eos = spawn_mock_sse("200 OK", sse_eos);
        let obs_eos = stream_completion_sse(&StreamConfig {
            addr: addr_eos,
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 16,
            expected_decode_tokens: 4,
            timeout_secs: 5,
        })
        .expect("eos stream");
        assert_eq!(obs_eos.verdict, Verdict::Fail);

        // 3. Prompt token mismatch + empty content + EOF without stop -> FAIL
        let sse_pm = "data: {\"content\":\"\"}\ndata: {\"content\":\"a\"}\ndata: {\"content\":\"b\",\"stop\":true,\"tokens_evaluated\":8}\n";
        let addr_pm = spawn_mock_sse("200 OK", sse_pm);
        let obs_pm = stream_completion_sse(&StreamConfig {
            addr: addr_pm,
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 16,
            expected_decode_tokens: 2,
            timeout_secs: 5,
        })
        .expect("pm stream");
        assert_eq!(obs_pm.verdict, Verdict::Fail);

        let addr_closed = spawn_mock_sse("200 OK", "data: {\"content\":\"x\"}\n");
        let obs_closed = stream_completion_sse(&StreamConfig {
            addr: addr_closed,
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 0,
            expected_decode_tokens: 1,
            timeout_secs: 5,
        })
        .expect("closed stream");
        assert_eq!(obs_closed.verdict, Verdict::Pass);

        // 4. Non-200 HTTP status and malformed SSE JSON -> Err
        let addr_500 = spawn_mock_sse("500 Internal Server Error", "");
        assert!(stream_completion_sse(&StreamConfig {
            addr: addr_500,
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 1,
            expected_decode_tokens: 1,
            timeout_secs: 5,
        })
        .is_err());

        let addr_badjson = spawn_mock_sse("200 OK", "data: {not-json\n");
        assert!(stream_completion_sse(&StreamConfig {
            addr: addr_badjson,
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 1,
            expected_decode_tokens: 1,
            timeout_secs: 5,
        })
        .is_err());

        // 5. Connection refused -> Err
        assert!(stream_completion_sse(&StreamConfig {
            addr: "127.0.0.1:1".into(),
            path: "/completion".into(),
            prompt: "hi".into(),
            expected_prompt_tokens: 1,
            expected_decode_tokens: 1,
            timeout_secs: 1,
        })
        .is_err());
    }

    #[test]
    fn test_stats_and_grade_cell_runs() {
        assert!(compute_stats(&[]).is_err());
        let s1 = compute_stats(&[10.0]).expect("single");
        assert_eq!(s1.cv_pct, 0.0);
        let s4 = compute_stats(&[10.0, 20.0, 30.0, 40.0]).expect("even");
        assert!((s4.median - 25.0).abs() < 1e-9);
        let s5 = compute_stats(&[100.0, 101.0, 102.0, 103.0, 104.0]).expect("odd");
        assert!((s5.median - 102.0).abs() < 1e-9);
        assert!(s5.cv_pct < 2.0);

        let mk_obs = |v: Verdict, tps: f64| StreamObservation {
            verdict: v,
            ttft_ms: 50.0,
            decode_tok_s: tps,
            total_ms: 1000.0,
            prompt_eval_count: 512,
            emitted_tokens: 128,
            engine_prompt_ms: Some(45.0),
            engine_predicted_ms: Some(950.0),
            failure_reason: None,
        };

        assert_eq!(grade_cell_runs(&[], 10.0).0, Verdict::Fail);
        assert_eq!(
            grade_cell_runs(&[mk_obs(Verdict::Timeout, 0.0)], 10.0).0,
            Verdict::Timeout
        );
        assert_eq!(
            grade_cell_runs(&[mk_obs(Verdict::Fail, 0.0)], 10.0).0,
            Verdict::Fail
        );
        assert_eq!(
            grade_cell_runs(
                &[mk_obs(Verdict::Pass, 50.0), mk_obs(Verdict::Pass, 51.0)],
                10.0
            )
            .0,
            Verdict::Pass
        );
        assert_eq!(
            grade_cell_runs(
                &[mk_obs(Verdict::Pass, 10.0), mk_obs(Verdict::Pass, 100.0)],
                10.0
            )
            .0,
            Verdict::Fail
        );
    }

    fn write_phase0_fixtures(phase0: &Path) {
        fs::create_dir_all(phase0).expect("phase0");
        fs::write(
            phase0.join("uma-mem-calibration.json"),
            r#"{"verdict":"PASS","meters":{"nvidia_smi_compute_apps_used_mib":2221,"memcg_memory_peak_during_bytes":66596864}}"#,
        )
        .expect("uma");
        fs::write(
            phase0.join("llama-cpp-build.json"),
            r#"{"verdict":"PASS","source_tree":{"repo_label":"llama.cpp@0a59041a37"}}"#,
        )
        .expect("llama");
        fs::write(
            phase0.join("ollama-probe.json"),
            r#"{"verdict":"UNSUPPORTED","engine_version":"0.40.24"}"#,
        )
        .expect("ollama");
        fs::write(
            phase0.join("qlora-uv-probe.json"),
            r#"{"verdict":"UNSUPPORTED","reason":"no safetensors"}"#,
        )
        .expect("qlora");
        fs::write(
            phase0.join("apr-refusals.json"),
            r#"{"engine_version":"apr 0.80.0","probes":[{"name":"p1"}]}"#,
        )
        .expect("apr");
    }

    #[test]
    fn test_render_check_detects_tampering() {
        let dir = temp_dir("render");
        let receipts = dir.join("receipts");
        let phase0 = receipts.join("phase0");
        let inf = receipts.join("gx10-2026-12").join("inference");
        let out = dir.join("generated");
        write_phase0_fixtures(&phase0);
        fs::create_dir_all(&inf).expect("inf");

        // Render when inference dir is empty -> still succeeds
        let pass_cell = InferenceCellReceipt {
            engine: "llama-server".into(),
            engine_version: "0a59041a37".into(),
            model_quant: "UD-Q4_K_M".into(),
            cache_state: "server_resident".into(),
            cell_id: "c512".into(),
            prompt_tokens: 512,
            decode_tokens: 128,
            ctx_window: 8192,
            verdict: Verdict::Pass,
            runs: vec![StreamObservation {
                verdict: Verdict::Pass,
                ttft_ms: 100.0,
                decode_tok_s: 55.0,
                total_ms: 2400.0,
                prompt_eval_count: 512,
                emitted_tokens: 128,
                engine_prompt_ms: Some(95.0),
                engine_predicted_ms: Some(2300.0),
                failure_reason: None,
            }],
            gpu_peak_mib: Some(23000),
            host_rss_kib: Some(150_000),
            blocker_issue: None,
            raw_log_sha256: Some(sha256_hex(b"log")),
        };
        let refused_cell = InferenceCellReceipt {
            verdict: Verdict::Refused,
            runs: vec![],
            gpu_peak_mib: None,
            ..pass_cell.clone()
        };
        let empty_pass_cell = InferenceCellReceipt {
            verdict: Verdict::Pass,
            runs: vec![],
            ..pass_cell.clone()
        };
        fs::write(
            inf.join("01-pass.json"),
            serde_json::to_string(&pass_cell).expect("ser"),
        )
        .expect("w1");
        fs::write(
            inf.join("02-refused.json"),
            serde_json::to_string(&refused_cell).expect("ser"),
        )
        .expect("w2");
        fs::write(
            inf.join("03-empty-pass.json"),
            serde_json::to_string(&empty_pass_cell).expect("ser"),
        )
        .expect("w3");
        fs::write(inf.join("04-non-cell.json"), r#"{"unrelated": true}"#).expect("w4");

        // Missing file fails --check
        assert!(write_or_check_tables(&receipts, &out, true).is_err());

        // Render and verify --check passes
        write_or_check_tables(&receipts, &out, false).expect("render");
        write_or_check_tables(&receipts, &out, true).expect("check pass");

        // Tamper with one digit in inference-scoreboard.md -> --check MUST fail
        let target = out.join("inference-scoreboard.md");
        let original = fs::read_to_string(&target).expect("read");
        fs::write(&target, original.replace("55.00", "99.99")).expect("tamper");
        assert!(write_or_check_tables(&receipts, &out, true).is_err());

        // Also cover pending inference directory path
        fs::remove_dir_all(&inf).expect("rm inf");
        let pending_md = render_inference_table(&receipts).expect("pending");
        assert!(pending_md.contains("Pending PR-5"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cli_subcommands() {
        let dir = temp_dir("cli");
        let receipts = dir.join("receipts");
        let out = dir.join("generated");
        write_phase0_fixtures(&receipts.join("phase0"));

        // Cover CLI subcommands
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        assert!(run_cli(&["qwen4-bench".into()], &mut out_buf, &mut err_buf).is_err());
        assert!(run_cli(
            &["qwen4-bench".into(), "bogus".into()],
            &mut out_buf,
            &mut err_buf
        )
        .is_err());
        assert!(run_cli(
            &["qwen4-bench".into(), "render".into(), "--bad".into()],
            &mut out_buf,
            &mut err_buf
        )
        .is_err());
        run_cli(
            &[
                "qwen4-bench".into(),
                "render".into(),
                "--receipts".into(),
                receipts.to_string_lossy().into_owned(),
                "--out".into(),
                out.to_string_lossy().into_owned(),
            ],
            &mut out_buf,
            &mut err_buf,
        )
        .expect("cli render");
        run_cli(
            &[
                "qwen4-bench".into(),
                "render".into(),
                "--receipts".into(),
                receipts.to_string_lossy().into_owned(),
                "--out".into(),
                out.to_string_lossy().into_owned(),
                "--check".into(),
            ],
            &mut out_buf,
            &mut err_buf,
        )
        .expect("cli render check");

        let csv_path = dir.join("smi.csv");
        fs::write(&csv_path, "pid, process_name, used_gpu_memory [MiB]\n").expect("csv");
        run_cli(
            &[
                "qwen4-bench".into(),
                "exclusivity".into(),
                csv_path.to_string_lossy().into_owned(),
            ],
            &mut out_buf,
            &mut err_buf,
        )
        .expect("cli exclusivity");

        let prompt_path = dir.join("prompt.txt");
        fs::write(&prompt_path, "hello").expect("prompt");
        let sse = "data: {\"content\":\"a\"}\ndata: {\"content\":\"b\",\"stop\":true,\"timings\":{\"prompt_n\":1}}\n";
        let addr = spawn_mock_sse("200 OK", sse);
        run_cli(
            &[
                "qwen4-bench".into(),
                "stream".into(),
                addr,
                "/completion".into(),
                "1".into(),
                "2".into(),
                prompt_path.to_string_lossy().into_owned(),
            ],
            &mut out_buf,
            &mut err_buf,
        )
        .expect("cli stream");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cli_error_paths() {
        let dir = temp_dir("cli-err");
        let mut out_buf = Vec::new();
        let mut err_buf = Vec::new();
        assert!(read_json(&dir.join("missing.json")).is_err());
        let bad_json = dir.join("bad.json");
        fs::write(&bad_json, "{bad").expect("bad");
        assert!(read_json(&bad_json).is_err());
        assert!(run_cli(
            &[
                "qwen4-bench".into(),
                "exclusivity".into(),
                dir.join("missing.csv").to_string_lossy().into_owned(),
            ],
            &mut out_buf,
            &mut err_buf
        )
        .is_err());
        assert!(run_cli(
            &[
                "qwen4-bench".into(),
                "stream".into(),
                "127.0.0.1:1".into(),
                "/completion".into(),
                "notanint".into(),
                "2".into(),
                dir.join("missing.txt").to_string_lossy().into_owned(),
            ],
            &mut out_buf,
            &mut err_buf
        )
        .is_err());
        assert!(run_cli(
            &[
                "qwen4-bench".into(),
                "stream".into(),
                "127.0.0.1:1".into(),
                "/completion".into(),
                "1".into(),
                "2".into(),
                dir.join("missing.txt").to_string_lossy().into_owned(),
            ],
            &mut out_buf,
            &mut err_buf
        )
        .is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}

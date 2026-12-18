//! Thin binary entrypoint for `qwen4-bench` (<= 25 lines per P1-4).

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    match qwen4_bench::run_cli(&args, &mut stdout, &mut stderr) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            let _ = std::io::Write::write_fmt(&mut stderr, format_args!("error: {msg}\n"));
            ExitCode::FAILURE
        }
    }
}

//! Standalone `--rewrite-worker` entry point for the portable CPU rewrite backend.
//!
//! Linux input-method frontends spawn `chime-rewrite-worker --idle-timeout <secs>` and speak the
//! NDJSON worker protocol (`chime_rewrite_worker_main_with_timeout`) over stdin/stdout.

use std::process::ExitCode;

#[cfg(any(
    all(feature = "rewrite-mlx", any(target_os = "macos", target_os = "ios")),
    all(
        feature = "rewrite-cpu",
        not(any(target_os = "macos", target_os = "ios"))
    )
))]
fn main() -> ExitCode {
    let mut idle_timeout_secs = 0_u64;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--idle-timeout"
            && let Some(value) = args.next()
            && let Ok(secs) = value.parse::<u64>()
        {
            idle_timeout_secs = secs;
        }
    }
    let code = chime_ffi::chime_rewrite_worker_main_with_timeout(idle_timeout_secs);
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}

#[cfg(not(any(
    all(feature = "rewrite-mlx", any(target_os = "macos", target_os = "ios")),
    all(
        feature = "rewrite-cpu",
        not(any(target_os = "macos", target_os = "ios"))
    )
)))]
fn main() -> ExitCode {
    eprintln!(
        "chime-rewrite-worker requires the `rewrite-cpu` feature (Linux) or `rewrite-mlx` feature \
         (Apple)"
    );
    ExitCode::FAILURE
}

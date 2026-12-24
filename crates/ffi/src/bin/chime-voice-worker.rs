//! Standalone `--voice-worker` entry point for the portable CPU voice backend.
//!
//! `VoiceCoordinator` spawns `executable --voice-worker --idle-timeout <secs>`. Linux hosts can
//! point `chime_voice_start` at this binary, which simply forwards to the same C-ABI
//! `chime_voice_worker_main` entry point used by the macOS app bundle.

use std::process::ExitCode;

#[cfg(any(
    all(feature = "voice-mlx", any(target_os = "macos", target_os = "ios")),
    all(
        feature = "voice-cpu",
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
    let code = chime_ffi::chime_voice_worker_main(idle_timeout_secs);
    ExitCode::from(u8::try_from(code).unwrap_or(1))
}

#[cfg(not(any(
    all(feature = "voice-mlx", any(target_os = "macos", target_os = "ios")),
    all(
        feature = "voice-cpu",
        not(any(target_os = "macos", target_os = "ios"))
    )
)))]
fn main() -> ExitCode {
    eprintln!(
        "chime-voice-worker requires the `voice-cpu` feature (Linux) or `voice-mlx` feature \
         (Apple)"
    );
    ExitCode::FAILURE
}

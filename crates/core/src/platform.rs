//! Host-platform abstractions shared across macOS and Linux hosts.
//!
//! ## Secure input
//!
//! macOS hosts read `IsSecureEventInputEnabled()` and pass the flag per keystroke via
//! [`KeyEvent::secure_input`], or push it once through
//! [`ChimeEngine::set_host_secure_input`]. Linux hosts (Fcitx5) report password/protected client
//! state through the same setter or per-event flag. The engine treats either source as active and
//! consumes/reset keys without recording input; when a host cannot determine secure-input state it
//! must fail closed by passing `false` for normal state and `true` for password fields.
//!
//! ## Host application identity
//!
//! `app_bundle_id` is retained on the wire (C ABI, JSON, SQLite columns) for backward
//! compatibility, but it now carries a normalized platform-agnostic `host_app_id`: the bundle
//! identifier on macOS (`md.obsidian`) and the program name / `WM_CLASS` on Linux (`firefox`,
//! `org.gnome.Nautilus`).

use std::sync::atomic::{AtomicBool, Ordering};

/// Source of secure-input state for a host platform.
pub trait SecureInputState: std::fmt::Debug + Send + Sync {
    /// Returns `true` while the focused client is a protected input field.
    fn is_secure_input(&self) -> bool;
}

/// Thread-safe host-pushed secure-input flag.
///
/// The default is `false` (normal editable client). Hosts update it when focus moves between
/// normal and password/secure clients, and the engine consults it on every key event.
#[derive(Debug, Default)]
pub struct HostSecureInput {
    active: AtomicBool,
}

impl HostSecureInput {
    /// Creates an inactive secure-input flag.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
        }
    }

    /// Updates the flag from the host's focused-client state.
    pub fn set(&self, active: bool) {
        self.active.store(active, Ordering::Release);
    }

    /// Returns the current host-pushed secure-input flag.
    #[must_use]
    pub fn get(&self) -> bool {
        self.is_secure_input()
    }
}

impl SecureInputState for HostSecureInput {
    fn is_secure_input(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }
}

/// Combines a per-event secure-input flag with the host-pushed secure-input state.
#[must_use]
pub fn effective_secure_input(event_flag: bool, host: &dyn SecureInputState) -> bool {
    event_flag || host.is_secure_input()
}

/// Normalizes a host-supplied application identity for per-app affinity and session semantics.
///
/// Accepts macOS bundle identifiers and Linux program names / `WM_CLASS` values. Surrounding
/// whitespace and NUL bytes are removed and interior control characters are stripped; case is
/// preserved to avoid changing existing per-app records.
#[must_use]
pub fn normalize_host_app_id(raw: &str) -> String {
    let trimmed = raw.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    if trimmed.is_empty() {
        return String::new();
    }
    trimmed.chars().filter(|c| !c.is_control()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_host_app_id_trims_and_strips_controls() {
        assert_eq!(normalize_host_app_id("  md.obsidian\n"), "md.obsidian");
        assert_eq!(
            normalize_host_app_id("\torg.gnome.Nautilus\0"),
            "org.gnome.Nautilus"
        );
        assert_eq!(normalize_host_app_id("fire\u{0}fox"), "firefox");
        assert_eq!(normalize_host_app_id("   \n\0"), "");
        assert_eq!(
            normalize_host_app_id("com.tencent.xinWeChat"),
            "com.tencent.xinWeChat"
        );
    }

    #[test]
    fn host_secure_input_round_trips() {
        let host = HostSecureInput::new();
        assert!(!host.get());
        assert!(!effective_secure_input(false, &host));
        host.set(true);
        assert!(host.get());
        assert!(effective_secure_input(false, &host));
        assert!(effective_secure_input(true, &HostSecureInput::new()));
        host.set(false);
        assert!(!host.get());
    }

    #[test]
    fn engine_consumes_keys_while_host_reports_secure_input() {
        let mut engine = crate::ChimeEngine::new(crate::ChimeConfig::default());
        let sid = engine.create_session("  firefox\n");
        engine.set_host_secure_input(true);
        let blocked = engine.process_key(
            sid,
            crate::KeyEvent {
                ascii_char: b'n',
                key_code: 45,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            1,
        );
        assert!(!blocked.handled);
        assert!(blocked.preedit_text.is_empty());
        assert!(engine.host_secure_input());
        engine.set_host_secure_input(false);
        let accepted = engine.process_key(
            sid,
            crate::KeyEvent {
                ascii_char: b'n',
                key_code: 45,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            2,
        );
        assert!(accepted.handled);
        assert!(!engine.host_secure_input());
    }
}

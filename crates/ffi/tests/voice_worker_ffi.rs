//! Linux portable voice FFI + subprocess protocol integration tests.
#![cfg(all(
    feature = "voice-cpu",
    not(any(target_os = "macos", target_os = "ios"))
))]
#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::{
    ffi::{CStr, CString, c_char},
    fs,
    path::Path,
    ptr, thread,
    time::{Duration, Instant},
};

use chime_ffi::{
    ChimeVoiceHandle, chime_string_free, chime_voice_free, chime_voice_inprocess_create,
    chime_voice_inprocess_destroy, chime_voice_inprocess_last_error, chime_voice_new,
    chime_voice_snapshot, chime_voice_start,
};

fn free_c_string(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null(), "FFI returned null C string");
    // SAFETY: Pointer is a freshly allocated NUL-terminated string returned by FFI.
    let value = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: Frees the pointer exactly once.
    unsafe { chime_string_free(ptr) };
    value
}

fn write_dummy_pack(dir: &Path) {
    fs::write(dir.join("model.safetensors"), b"not-a-safetensors-file").unwrap();
    fs::write(dir.join("voice_config.json"), b"{}").unwrap();
    fs::write(dir.join("vocab.json"), b"{}").unwrap();
    fs::write(dir.join("merges.txt"), b"#version: 0.2\n").unwrap();
}

#[test]
fn portable_voice_worker_ffi_lifecycle_reports_invalid_pack_error() {
    let worker = env!("CARGO_BIN_EXE_chime-voice-worker");
    assert!(
        Path::new(worker).is_file(),
        "missing worker binary {worker}"
    );
    let dir = tempfile::tempdir().unwrap();
    write_dummy_pack(dir.path());

    let exe = CString::new(worker).unwrap();
    let model_dir = CString::new(dir.path().to_string_lossy().as_bytes()).unwrap();
    let system_prompt = CString::new("").unwrap();
    let prev_commit = CString::new("").unwrap();
    let output_style = CString::new("light_clean").unwrap();

    let handle: *mut ChimeVoiceHandle = chime_voice_new();
    assert!(!handle.is_null());

    // SAFETY: All pointers are valid NUL-terminated strings and `handle` is live.
    let err_ptr = unsafe {
        chime_voice_start(
            handle,
            exe.as_ptr(),
            model_dir.as_ptr(),
            system_prompt.as_ptr(),
            prev_commit.as_ptr(),
            false,
            30,
            output_style.as_ptr(),
        )
    };
    if !err_ptr.is_null() {
        let err = free_c_string(err_ptr);
        panic!("chime_voice_start failed: {err}");
    }

    let deadline = Instant::now() + Duration::from_secs(15);
    let mut terminal = false;
    while Instant::now() < deadline {
        // SAFETY: `handle` is live and owned by this test.
        let snap_ptr = unsafe { chime_voice_snapshot(handle) };
        let snap: serde_json::Value = serde_json::from_str(&free_c_string(snap_ptr)).unwrap();
        let state = snap["state"].as_str().unwrap_or_default();
        if state == "done" {
            assert!(
                snap["error"].as_str().is_some_and(|e| !e.is_empty()),
                "expected worker model-load error in snapshot: {snap}"
            );
            terminal = true;
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert!(terminal, "worker did not reach done state before timeout");

    // SAFETY: `handle` is live and freed exactly once.
    unsafe { chime_voice_free(handle) };
}

#[test]
fn portable_voice_inprocess_ffi_reports_missing_pack() {
    let missing = CString::new("/nonexistent/chime-voice-pack").unwrap();
    // SAFETY: `missing` is a valid NUL-terminated path string.
    let handle = unsafe { chime_voice_inprocess_create(missing.as_ptr()) };
    assert!(handle.is_null());
    // SAFETY: Returns null or a freshly allocated diagnostic string.
    let err = free_c_string(chime_voice_inprocess_last_error());
    assert!(!err.is_empty(), "expected last-error diagnostic");
    // SAFETY: Null handle is explicitly accepted.
    unsafe { chime_voice_inprocess_destroy(ptr::null_mut()) };
}

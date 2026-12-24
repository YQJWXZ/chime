#pragma once

#include "chime_bridge.hpp"

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace chime {

/// Physical modifier key relevant to Linux voice hotkeys.
enum class VoicePhysicalKey {
    Other,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    ShiftLeft,
    ShiftRight,
};

/// Host-facing events emitted by the background voice/rewrite pipeline.
enum class VoiceHostEventKind {
    /// Transient status line (recording/finishing/rewriting); show in preedit/auxiliary text.
    Status,
    /// Incremental live transcript while recording (portable CPU streaming preview).
    Preview,
    /// Final text ready to insert/replace the active selection.
    Commit,
    /// Fatal or recoverable error message; show as a toast without inserting text.
    Error,
    /// Voice session ended without text (cancelled/no-op/silence); clear UI.
    Idle,
};

struct VoiceHostEvent {
    VoiceHostEventKind kind = VoiceHostEventKind::Idle;
    std::string text;
};

/// Shared Linux voice input + selected-text rewrite coordinator.
///
/// Both the Fcitx5 addon and the IBus engine construct one instance. It owns:
/// - hold-to-talk hotkey matching (`[voice] enabled/linux_hotkey`);
/// - microphone capture via `parec`/`arecord`/`pw-record` (or `$CHIME_AUDIO_CAPTURE_CMD`);
/// - streaming PCM into `chime_voice_*` (`--voice-worker` protocol, portable CPU backend);
/// - optional primary-selection capture and a warm `chime-rewrite-worker` NDJSON child for
///   selected-text voice rewriting.
///
/// All blocking work happens on an internal worker thread. UI code calls [`handleHotkey`] /
/// [`cancel`] on the input-method thread and drains [`drainEvents`] when the wake callback fires.
class ChimeVoiceHost {
public:
    ChimeVoiceHost(ChimeBridge *bridge, std::function<void()> wake_callback);
    ~ChimeVoiceHost();

    ChimeVoiceHost(const ChimeVoiceHost &) = delete;
    ChimeVoiceHost &operator=(const ChimeVoiceHost &) = delete;

    /// Processes a modifier press/release. Returns true when the event belongs to voice input and
    /// must be swallowed by the input method.
    bool handleHotkey(VoicePhysicalKey key, bool pressed);

    /// Signals hotkey release / end of speech (same as the matching hotkey release).
    void requestStop();
    /// Cancels an active recording or in-flight recognition/rewrite.
    void cancel();
    /// Stops the worker thread and all child processes (idempotent).
    void shutdown();

    /// True while recording, recognizing, or rewriting.
    [[nodiscard]] bool active() const;

    /// Drains pending status/commit/error events (call on the input-method thread).
    [[nodiscard]] std::vector<VoiceHostEvent> drainEvents();

    /// Resolves the worker executable: explicit env override, compiled install path, then `PATH`.
    [[nodiscard]] static std::string resolveWorkerExecutable(const char *env_name,
                                                             const char *compiled_path,
                                                             const char *basename);
    /// Resolves `$CHIME_VOICE_MODEL_DIR` or `$XDG_DATA_HOME/chime/models/voice`.
    [[nodiscard]] static std::string resolveVoiceModelDir();
    /// Resolves `$CHIME_REWRITE_MODEL_DIR` or `$XDG_DATA_HOME/chime/models/rewrite`.
    [[nodiscard]] static std::string resolveRewriteModelDir();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace chime

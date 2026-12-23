#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct ChimeEngineHandle;

namespace chime {

/// Candidate view decoded from the `chime-ffi` JSON response.
struct CandidateInfo {
    std::string text;
    std::string kind;
    float score = 0.0F;
    std::size_t consumed_bytes = 0;
};

/// C++ view of `chime_core::EngineResponse` (see `crates/core/src/lib.rs`).
struct EngineResponse {
    bool valid = false;
    bool handled = false;
    std::string committed_text;
    std::string preedit_text;
    std::vector<CandidateInfo> candidates;
    std::size_t highlighted_index = 0;
    std::size_t page_index = 0;
    std::size_t total_pages = 0;
    std::size_t total_candidates = 0;
    std::vector<std::uint8_t> candidate_tones;
    bool inline_english_mode = false;
    bool chinese_punctuation = true;
    bool grid_expanded = false;
    std::string ghost_text;
    std::string candidate_layout = "horizontal";
    std::uint32_t candidate_font_size = 16;
    bool show_status_toast = false;
    std::size_t replace_prev_chars = 0;
    std::string toast_override;
    std::uint64_t generation_id = 0;
};

/// Platform-neutral key event handed to `chime_process_key`.
struct KeySpec {
    /// Printable ASCII byte (`0` for non-ASCII/special keys).
    std::uint8_t ascii = 0;
    /// macOS virtual key code understood by `chime_core::VirtualKey::from_code`.
    std::uint16_t key_code = 0;
    bool shift = false;
    bool has_command_or_ctrl = false;
    bool secure_input = false;
};

/// Physical modifier key reported by a Linux host.
enum class ModifierKey { ShiftLeft, ShiftRight, ControlLeft, ControlRight, CapsLock };

struct ModifierEvent {
    bool pressed = false;
    bool shift_down = false;
    bool control_down = false;
    bool alt_or_super_down = false;
    /// Monotonic host uptime in seconds, used for CapsLock debounce.
    double uptime_seconds = 0.0;
};

/// Pure modifier-tap state machine mirroring macOS `ChimeModifierToggleState`
/// (`macos/Sources/ChimeIME/ChimeBridge.swift`). A clean tap of the configured modifier toggles
/// inline English mode.
class ModifierTapState {
public:
    void setRule(std::string rule);
    [[nodiscard]] const std::string &rule() const { return rule_; }

    /// Call for every non-modifier key/mouse activity; taints any active modifier hold.
    void noteNonModifierActivity();

    /// Processes a modifier press/release and returns `true` when a clean tap completed.
    bool process(ModifierKey key, const ModifierEvent &event);

    void reset();

private:
    enum class TargetKind { Shift, Control };

    [[nodiscard]] bool targetIsControl() const;
    [[nodiscard]] bool sideAllowed(ModifierKey key) const;
    [[nodiscard]] bool anyTargetDown() const;
    [[nodiscard]] bool anyShiftDown() const;
    [[nodiscard]] bool anyControlDown() const;
    void updateDown(ModifierKey key, bool down);

    std::string rule_ = "both_shift";
    bool shift_left_down_ = false;
    bool shift_right_down_ = false;
    bool control_left_down_ = false;
    bool control_right_down_ = false;
    bool tainted_ = false;
    std::optional<ModifierKey> armed_modifier_;
    double last_caps_toggle_ = -1.0;
};

/// Splits `text` at the Unicode-character `cursor` offset into left/right UTF-8 substrings.
void splitSurroundingText(std::string_view text, unsigned int cursor, std::string *left,
                          std::string *right);

/// Parses one `EngineResponse` JSON document. Returns `std::nullopt` on malformed JSON.
std::optional<EngineResponse> parseEngineResponseJson(std::string_view json);

/// Thin, Fcitx-independent lifecycle/session/candidate wrapper around the `chime-ffi` C ABI.
///
/// All methods are expected to be called from a single host event-loop thread except the
/// thread-safe wake callback registered with `registerWakeCallback`.
class ChimeBridge {
public:
    /// Takes ownership of `engine` (may be null for an inert bridge).
    explicit ChimeBridge(ChimeEngineHandle *engine);
    ~ChimeBridge();

    ChimeBridge(const ChimeBridge &) = delete;
    ChimeBridge &operator=(const ChimeBridge &) = delete;

    /// Persistent engine rooted at platform default directories (`chime_engine_new_default`).
    static std::unique_ptr<ChimeBridge> createDefault(std::string_view resources_dir = {});
    /// In-memory engine with no filesystem writes (`chime_engine_new`), used by tests.
    static std::unique_ptr<ChimeBridge> createInMemory();

    [[nodiscard]] bool valid() const { return engine_ != nullptr; }
    [[nodiscard]] const std::string &lastError() const { return lastError_; }
    [[nodiscard]] ChimeEngineHandle *handle() const { return engine_; }

    std::uint64_t createSession(std::string_view app_identity);
    void destroySession(std::uint64_t session_id);
    void resetSession(std::uint64_t session_id);

    EngineResponse processKey(std::uint64_t session_id, const KeySpec &key);
    EngineResponse selectCandidate(std::uint64_t session_id, std::size_t page_relative_index);
    EngineResponse selectCandidateGlobal(std::uint64_t session_id, std::size_t global_index);
    EngineResponse commitComposition(std::uint64_t session_id);
    EngineResponse toggleEnglish(std::uint64_t session_id);
    EngineResponse togglePunctuation(std::uint64_t session_id);
    EngineResponse togglePanguSpacing(std::uint64_t session_id);
    EngineResponse toggleGrid(std::uint64_t session_id);
    EngineResponse editPreeditRaw(std::uint64_t session_id, std::string_view raw_utf8);

    void syncContext(std::uint64_t session_id, std::string_view left, std::string_view right);
    void syncContextFromSurrounding(std::uint64_t session_id, std::string_view full_text,
                                    unsigned int cursor);
    void setSecureInput(bool secure_input);
    /// Hot-reloads `config.toml`, dictionaries, and packs (`chime_reload_assets`).
    void reloadAssets();

    /// Registers a thread-safe wake callback invoked when async rerank work lands. On Linux the
    /// engine is offline so the C ABI never invokes it; callers still wire it for parity.
    void registerWakeCallback(std::function<void()> callback);

    /// Polls completed async Stage-2 rerank work (`valid == false` when no update is ready).
    EngineResponse pollAsyncRerank(std::uint64_t session_id);
    [[nodiscard]] bool hasPendingAsyncWork(std::uint64_t session_id) const;

    /// Reads a top-level string setting from `chime_get_config_json`.
    [[nodiscard]] std::string getConfigString(std::string_view key,
                                              const std::string &fallback) const;

private:
    EngineResponse decodeAndFree(char *raw_json);
    EngineResponse decodeOwnedResponse(char *raw_json) const;

    ChimeEngineHandle *engine_ = nullptr;
    std::function<void()> wake_callback_;
    std::string lastError_;
};

} // namespace chime

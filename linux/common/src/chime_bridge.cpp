#include "chime_bridge.hpp"

#include "chime_ffi.h"
#include "json.hpp"

#include <algorithm>
#include <utility>

namespace chime {
namespace {

constexpr std::size_t kMaxResponseCandidates = 256;

std::size_t utf8CharLength(unsigned char lead) {
    if (lead < 0x80) {
        return 1;
    }
    if ((lead >> 5U) == 0x6U) {
        return 2;
    }
    if ((lead >> 4U) == 0xEU) {
        return 3;
    }
    if ((lead >> 3U) == 0x1EU) {
        return 4;
    }
    return 1;
}

} // namespace

void ModifierTapState::setRule(std::string rule) {
    rule_ = std::move(rule);
    reset();
}

void ModifierTapState::reset() {
    shift_left_down_ = false;
    shift_right_down_ = false;
    control_left_down_ = false;
    control_right_down_ = false;
    tainted_ = false;
    armed_modifier_.reset();
    last_caps_toggle_ = -1.0;
}

bool ModifierTapState::targetIsControl() const {
    return rule_.find("control") != std::string::npos;
}

bool ModifierTapState::sideAllowed(ModifierKey key) const {
    if (rule_ == "both_shift") {
        return key == ModifierKey::ShiftLeft || key == ModifierKey::ShiftRight;
    }
    if (rule_ == "left_shift") {
        return key == ModifierKey::ShiftLeft;
    }
    if (rule_ == "right_shift") {
        return key == ModifierKey::ShiftRight;
    }
    if (rule_ == "both_control") {
        return key == ModifierKey::ControlLeft || key == ModifierKey::ControlRight;
    }
    if (rule_ == "left_control") {
        return key == ModifierKey::ControlLeft;
    }
    if (rule_ == "right_control") {
        return key == ModifierKey::ControlRight;
    }
    return false;
}

bool ModifierTapState::anyTargetDown() const {
    return targetIsControl() ? anyControlDown() : anyShiftDown();
}

bool ModifierTapState::anyShiftDown() const { return shift_left_down_ || shift_right_down_; }

bool ModifierTapState::anyControlDown() const {
    return control_left_down_ || control_right_down_;
}

void ModifierTapState::updateDown(ModifierKey key, bool down) {
    switch (key) {
    case ModifierKey::ShiftLeft:
        shift_left_down_ = down;
        break;
    case ModifierKey::ShiftRight:
        shift_right_down_ = down;
        break;
    case ModifierKey::ControlLeft:
        control_left_down_ = down;
        break;
    case ModifierKey::ControlRight:
        control_right_down_ = down;
        break;
    case ModifierKey::CapsLock:
        break;
    }
}

void ModifierTapState::noteNonModifierActivity() {
    if (anyTargetDown()) {
        tainted_ = true;
        armed_modifier_.reset();
    }
}

bool ModifierTapState::process(ModifierKey key, const ModifierEvent &event) {
    if (rule_ == "none") {
        reset();
        return false;
    }

    if (rule_ == "caps_lock") {
        if (key != ModifierKey::CapsLock || !event.pressed) {
            return false;
        }
        if (anyShiftDown() || anyControlDown() || event.alt_or_super_down) {
            return false;
        }
        if (last_caps_toggle_ >= 0.0 && event.uptime_seconds - last_caps_toggle_ < 0.15) {
            return false;
        }
        last_caps_toggle_ = event.uptime_seconds;
        return true;
    }

    if (key == ModifierKey::CapsLock) {
        return false;
    }

    const bool isControlKey = key == ModifierKey::ControlLeft || key == ModifierKey::ControlRight;
    const bool targetControl = targetIsControl();
    updateDown(key, event.pressed);

    if (isControlKey != targetControl) {
        // Opposing modifier kind: maintain down state for chord tainting, never toggles.
        if (event.pressed && anyTargetDown()) {
            tainted_ = true;
            armed_modifier_.reset();
        }
        return false;
    }

    if (event.pressed) {
        const bool otherTargetDown =
            targetControl ? (control_left_down_ && control_right_down_)
                          : (shift_left_down_ && shift_right_down_);
        const bool otherKindDown = targetControl ? anyShiftDown() : anyControlDown();
        if (tainted_ || otherTargetDown || otherKindDown || event.alt_or_super_down) {
            tainted_ = true;
            armed_modifier_.reset();
        } else if (sideAllowed(key)) {
            armed_modifier_ = key;
        } else {
            // A non-allowed side (e.g. right shift under left_shift rule) does not arm, but does
            // not taint a later independent tap either.
            armed_modifier_.reset();
        }
        return false;
    }

    bool toggle = false;
    if (armed_modifier_.has_value() && *armed_modifier_ == key) {
        const bool otherTargetDown = anyTargetDown();
        const bool otherKindDown = targetControl ? anyShiftDown() : anyControlDown();
        toggle = !tainted_ && sideAllowed(key) && !otherTargetDown && !otherKindDown &&
                 !event.alt_or_super_down;
    }
    if (!anyTargetDown()) {
        tainted_ = false;
        armed_modifier_.reset();
    }
    return toggle;
}

void splitSurroundingText(std::string_view text, unsigned int cursor, std::string *left,
                          std::string *right) {
    left->clear();
    right->clear();
    if (cursor == 0) {
        right->assign(text);
        return;
    }
    std::size_t offset = 0;
    unsigned int chars = 0;
    while (offset < text.size() && chars < cursor) {
        std::size_t step = utf8CharLength(static_cast<unsigned char>(text[offset]));
        if (offset + step > text.size()) {
            step = text.size() - offset;
        }
        offset += step;
        ++chars;
    }
    left->assign(text.substr(0, offset));
    right->assign(text.substr(offset));
}

std::optional<EngineResponse> parseEngineResponseJson(std::string_view json) {
    auto root = json::parse(json);
    if (!root || !root->isObject()) {
        return std::nullopt;
    }
    const json::Value &obj = *root;
    EngineResponse response;
    response.valid = true;
    response.handled = obj.boolOr("handled", false);
    response.committed_text = obj.stringOr("committed_text");
    response.preedit_text = obj.stringOr("preedit_text");
    response.highlighted_index = static_cast<std::size_t>(obj.uintOr("highlighted_index", 0));
    response.page_index = static_cast<std::size_t>(obj.uintOr("page_index", 0));
    response.total_pages = static_cast<std::size_t>(obj.uintOr("total_pages", 0));
    response.total_candidates = static_cast<std::size_t>(obj.uintOr("total_candidates", 0));
    response.inline_english_mode = obj.boolOr("inline_english_mode", false);
    response.chinese_punctuation = obj.boolOr("chinese_punctuation", true);
    response.grid_expanded = obj.boolOr("grid_expanded", false);
    response.ghost_text = obj.stringOr("ghost_text");
    response.candidate_layout = obj.stringOr("candidate_layout", "horizontal");
    response.candidate_font_size = static_cast<std::uint32_t>(obj.uintOr("candidate_font_size", 16));
    response.show_status_toast = obj.boolOr("show_status_toast", false);
    response.replace_prev_chars = static_cast<std::size_t>(obj.uintOr("replace_prev_chars", 0));
    response.toast_override = obj.stringOr("toast_override");
    response.generation_id = obj.uintOr("generation_id", 0);

    if (const json::Value *candidates = obj.find("candidates");
        candidates && candidates->isArray()) {
        const std::size_t count = std::min(candidates->array.size(), kMaxResponseCandidates);
        response.candidates.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const json::Value &item = candidates->array[i];
            if (!item.isObject()) {
                continue;
            }
            CandidateInfo candidate;
            candidate.text = item.stringOr("text");
            candidate.kind = item.stringOr("kind", "Exact");
            candidate.score = static_cast<float>(item.numberOr("score", 0.0));
            candidate.consumed_bytes =
                static_cast<std::size_t>(item.uintOr("consumed_bytes", 0));
            response.candidates.push_back(std::move(candidate));
        }
    }

    if (const json::Value *tones = obj.find("candidate_tones"); tones && tones->isArray()) {
        response.candidate_tones.reserve(tones->array.size());
        for (const json::Value &tone : tones->array) {
            if (!tone.isNumber()) {
                response.candidate_tones.push_back(0);
                continue;
            }
            const int value = static_cast<int>(tone.number);
            response.candidate_tones.push_back(
                static_cast<std::uint8_t>(std::clamp(value, 0, 255)));
        }
    }
    return response;
}

std::unique_ptr<ChimeBridge> ChimeBridge::createDefault(std::string_view resources_dir) {
    std::string resources(resources_dir);
    ChimeEngineHandle *engine = chime_engine_new_default(resources.empty() ? nullptr : resources.c_str());
    return std::make_unique<ChimeBridge>(engine);
}

std::unique_ptr<ChimeBridge> ChimeBridge::createInMemory() {
    return std::make_unique<ChimeBridge>(chime_engine_new());
}

ChimeBridge::ChimeBridge(ChimeEngineHandle *engine) : engine_(engine), voice_(chime_voice_new()) {}

ChimeBridge::~ChimeBridge() {
    if (voice_) {
        chime_voice_shutdown_worker(voice_);
        chime_voice_free(voice_);
        voice_ = nullptr;
    }
    if (engine_) {
        chime_register_async_wake_callback(engine_, nullptr, nullptr);
        chime_engine_free(engine_);
        engine_ = nullptr;
    }
}

std::uint64_t ChimeBridge::createSession(std::string_view app_identity) {
    if (!engine_) {
        lastError_ = "engine unavailable";
        return 0;
    }
    const std::string app(app_identity);
    const std::uint64_t id = chime_session_create(engine_, app.c_str());
    if (id == 0) {
        lastError_ = "chime_session_create failed";
    }
    return id;
}

void ChimeBridge::destroySession(std::uint64_t session_id) {
    if (engine_ && session_id != 0) {
        chime_session_destroy(engine_, session_id);
    }
}

void ChimeBridge::resetSession(std::uint64_t session_id) {
    if (engine_ && session_id != 0) {
        chime_reset_session(engine_, session_id);
    }
}

EngineResponse ChimeBridge::decodeAndFree(char *raw_json) {
    if (raw_json == nullptr) {
        lastError_ = "chime-ffi returned null response JSON";
        return {};
    }
    const auto parsed = parseEngineResponseJson(raw_json);
    chime_string_free(raw_json);
    if (!parsed) {
        lastError_ = "failed to parse chime-ffi response JSON";
        return {};
    }
    return *parsed;
}

EngineResponse ChimeBridge::decodeOwnedResponse(char *raw_json) const {
    if (raw_json == nullptr) {
        return {};
    }
    const auto parsed = parseEngineResponseJson(raw_json);
    chime_string_free(raw_json);
    return parsed.value_or(EngineResponse{});
}

EngineResponse ChimeBridge::processKey(std::uint64_t session_id, const KeySpec &key) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_process_key(engine_, session_id, key.ascii, key.key_code,
                                           key.shift, key.has_command_or_ctrl, key.secure_input));
}

EngineResponse ChimeBridge::selectCandidate(std::uint64_t session_id,
                                            std::size_t page_relative_index) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_select_candidate(engine_, session_id, page_relative_index));
}

EngineResponse ChimeBridge::selectCandidateGlobal(std::uint64_t session_id,
                                                  std::size_t global_index) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_select_candidate_global(engine_, session_id, global_index));
}

EngineResponse ChimeBridge::commitComposition(std::uint64_t session_id) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_commit_composition(engine_, session_id));
}

EngineResponse ChimeBridge::toggleEnglish(std::uint64_t session_id) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_toggle_english(engine_, session_id));
}

EngineResponse ChimeBridge::togglePunctuation(std::uint64_t session_id) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_toggle_punctuation(engine_, session_id));
}

EngineResponse ChimeBridge::togglePanguSpacing(std::uint64_t session_id) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_toggle_pangu_spacing(engine_, session_id));
}

EngineResponse ChimeBridge::toggleGrid(std::uint64_t session_id) {
    if (!engine_) {
        return {};
    }
    return decodeAndFree(chime_toggle_grid(engine_, session_id));
}

EngineResponse ChimeBridge::editPreeditRaw(std::uint64_t session_id, std::string_view raw_utf8) {
    if (!engine_) {
        return {};
    }
    const std::string raw(raw_utf8);
    return decodeAndFree(chime_edit_preedit_raw(engine_, session_id, raw.c_str()));
}

void ChimeBridge::syncContext(std::uint64_t session_id, std::string_view left,
                              std::string_view right) {
    if (!engine_ || session_id == 0) {
        return;
    }
    const std::string left_str(left);
    const std::string right_str(right);
    chime_sync_context_ex(engine_, session_id, left_str.c_str(), right_str.c_str());
}

void ChimeBridge::syncContextFromSurrounding(std::uint64_t session_id, std::string_view full_text,
                                             unsigned int cursor) {
    std::string left;
    std::string right;
    splitSurroundingText(full_text, cursor, &left, &right);
    syncContext(session_id, left, right);
}

void ChimeBridge::setSecureInput(bool secure_input) {
    if (engine_) {
        chime_engine_set_secure_input(engine_, secure_input);
    }
}

void ChimeBridge::reloadAssets() {
    if (engine_) {
        chime_reload_assets(engine_);
    }
}

void ChimeBridge::registerWakeCallback(std::function<void()> callback) {
    wake_callback_ = std::move(callback);
    if (!engine_) {
        return;
    }
    if (wake_callback_) {
        chime_register_async_wake_callback(
            engine_, this, [](void *ctx) {
                auto *self = static_cast<ChimeBridge *>(ctx);
                if (self && self->wake_callback_) {
                    self->wake_callback_();
                }
            });
    } else {
        chime_register_async_wake_callback(engine_, nullptr, nullptr);
    }
}

EngineResponse ChimeBridge::pollAsyncRerank(std::uint64_t session_id) {
    if (!engine_) {
        return {};
    }
    return decodeOwnedResponse(chime_poll_async_rerank(engine_, session_id));
}

bool ChimeBridge::hasPendingAsyncWork(std::uint64_t session_id) const {
    if (!engine_ || session_id == 0) {
        return false;
    }
    return chime_has_pending_async_work(engine_, session_id);
}

std::string ChimeBridge::getConfigString(std::string_view key, const std::string &fallback) const {
    if (!engine_) {
        return fallback;
    }
    char *raw = chime_get_config_json(engine_);
    if (raw == nullptr) {
        return fallback;
    }
    const std::string result = [&]() {
        auto root = json::parse(raw);
        if (!root || !root->isObject()) {
            return fallback;
        }
        return root->stringOr(key, fallback);
    }();
    chime_string_free(raw);
    return result;
}

VoiceConfigView ChimeBridge::getVoiceConfig() const {
    VoiceConfigView view;
    if (!engine_) {
        return view;
    }
    char *raw = chime_get_config_json(engine_);
    if (raw == nullptr) {
        return view;
    }
    auto root = json::parse(raw);
    chime_string_free(raw);
    if (!root || !root->isObject()) {
        return view;
    }
    view.pangu_spacing = root->boolOr("pangu_spacing", true);
    const json::Value *voice = root->find("voice");
    if (!voice || !voice->isObject()) {
        return view;
    }
    view.enabled = voice->boolOr("enabled", false);
    view.linux_hotkey = voice->stringOr("linux_hotkey", "right_control");
    view.trigger_mode = voice->stringOr("trigger_mode", "hold");
    view.live_preview = voice->boolOr("live_preview", false);
    view.max_record_secs = voice->uintOr("max_record_secs", 600);
    view.output_style = voice->stringOr("output_style", "light_clean");
    view.allow_clipboard_fallback = voice->boolOr("allow_clipboard_fallback", false);
    view.auto_unload_idle = voice->boolOr("auto_unload_idle", false);
    view.idle_unload_minutes = voice->uintOr("idle_unload_minutes", 5);
    return view;
}

bool ChimeBridge::voiceStart(const std::string &executable_path, const std::string &model_dir,
                             const std::string &system_prompt, const std::string &prev_commit,
                             bool live_preview, std::uint64_t max_record_secs,
                             const std::string &output_style, std::string *error) {
    if (!voice_) {
        if (error) {
            *error = "voice handle unavailable";
        }
        return false;
    }
    char *err = chime_voice_start(voice_, executable_path.c_str(), model_dir.c_str(),
                                  system_prompt.c_str(), prev_commit.c_str(), live_preview,
                                  max_record_secs, output_style.c_str());
    if (err == nullptr) {
        return true;
    }
    if (error) {
        *error = err;
    }
    chime_string_free(err);
    return false;
}

void ChimeBridge::voicePushPcm(const float *samples, std::size_t len) {
    if (voice_ && samples != nullptr && len > 0) {
        chime_voice_push_pcm(voice_, samples, len);
    }
}

void ChimeBridge::voiceStop() {
    if (voice_) {
        chime_voice_stop(voice_);
    }
}

void ChimeBridge::voiceCancel() {
    if (voice_) {
        chime_voice_cancel(voice_);
    }
}

void ChimeBridge::voiceEnd() {
    if (voice_) {
        chime_voice_end(voice_);
    }
}

void ChimeBridge::voiceSetIdleTimeout(std::uint64_t idle_timeout_secs) {
    if (voice_) {
        chime_voice_set_idle_timeout(voice_, idle_timeout_secs);
    }
}

void ChimeBridge::voiceShutdownWorker() {
    if (voice_) {
        chime_voice_shutdown_worker(voice_);
    }
}

VoiceSnapshotView ChimeBridge::voiceTakeSnapshot() {
    VoiceSnapshotView view;
    if (!voice_) {
        return view;
    }
    char *raw = chime_voice_snapshot(voice_);
    if (raw == nullptr) {
        return view;
    }
    auto root = json::parse(raw);
    chime_string_free(raw);
    if (!root || !root->isObject()) {
        return view;
    }
    view.state = root->stringOr("state", "idle");
    view.text = root->stringOr("text");
    view.level = static_cast<float>(root->numberOr("level", 0.0));
    view.elapsed_ms = root->uintOr("elapsed_ms", 0);
    view.busy = root->boolOr("busy", false);
    view.loading_model = root->boolOr("loading_model", false);
    if (const json::Value *err = root->find("error"); err && err->isString()) {
        view.has_error = true;
        view.error = err->string;
    }
    view.limit_reached = root->boolOr("limit_reached", false);
    view.replace_prev = root->boolOr("replace_prev", false);
    view.noop = root->boolOr("noop", false);
    view.native_written = root->boolOr("native_written", false);
    return view;
}

} // namespace chime

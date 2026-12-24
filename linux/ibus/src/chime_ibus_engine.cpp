#include "chime_ibus_engine.hpp"

#include "chime_ibus_keymap.hpp"
#include "chime_voice_host.hpp"

#include <ibus.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace {

using chime::ChimeBridge;
using chime::EngineResponse;
using chime::ModifierEvent;
using chime::ModifierKey;
using chime::ModifierTapState;

double monotonicNowSeconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

bool hasCoreDictionary(const std::string &dir) {
    if (dir.empty()) {
        return false;
    }
    std::error_code ec;
    return std::filesystem::is_regular_file(std::filesystem::path(dir) / "core.imedict", ec);
}

std::string defaultResourcesDir() {
#ifdef CHIME_DEFAULT_RESOURCES_DIR
    return CHIME_DEFAULT_RESOURCES_DIR;
#else
    return {};
#endif
}

/// Locates a directory containing `core.imedict`. Order: `CHIME_RESOURCES_DIR`, the installed
/// share dir, then the user XDG data dir.
std::string findResourcesDir() {
    if (const char *env = std::getenv("CHIME_RESOURCES_DIR"); env && hasCoreDictionary(env)) {
        return env;
    }
    const std::string installed = defaultResourcesDir();
    if (hasCoreDictionary(installed)) {
        return installed;
    }
    const char *xdgData = std::getenv("XDG_DATA_HOME");
    std::string userDir;
    if (xdgData && *xdgData) {
        userDir = std::string(xdgData) + "/chime";
    } else if (const char *home = std::getenv("HOME"); home && *home) {
        userDir = std::string(home) + "/.local/share/chime";
    }
    if (hasCoreDictionary(userDir)) {
        return userDir;
    }
    return {};
}

std::string configFilePath() {
    const char *xdgConfig = std::getenv("XDG_CONFIG_HOME");
    if (xdgConfig && *xdgConfig) {
        return std::string(xdgConfig) + "/chime/config.toml";
    }
    const char *home = std::getenv("HOME");
    if (home && *home) {
        return std::string(home) + "/.config/chime/config.toml";
    }
    return {};
}

} // namespace

struct ChimeIbusEngine {
    IBusEngine parent_instance;
    struct State;
    State *state;
};

struct ChimeIbusEngineClass {
    IBusEngineClass parent_class;
};

struct ChimeIbusEngine::State {
    std::unique_ptr<ChimeBridge> bridge;
    std::uint64_t session_id = 0;
    bool session_ready = false;
    ModifierTapState modifier;
    EngineResponse last_response;
    std::string toggle_rule = "both_shift";
    std::filesystem::file_time_type config_mtime{};
    bool config_mtime_known = false;
    bool secure_input = false;
    guint purpose = IBUS_INPUT_PURPOSE_FREE_FORM;
    guint hints = 0;
    guint client_capabilities = 0;
    std::string client_program = "ibus";
    bool enabled = false;
    bool has_focus = false;
    bool surrounding_valid = false;
    std::string surrounding_text;
    unsigned int surrounding_cursor = 0;
    guint fallback_source = 0;
    guint aux_source = 0;
    bool voice_ui_shown = false;
    std::unique_ptr<chime::ChimeVoiceHost> voice_host;
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);
    ChimeIbusEngine *engine = nullptr;
};

G_DEFINE_TYPE(ChimeIbusEngine, chime_ibus_engine, IBUS_TYPE_ENGINE)

#define CHIME_IBUS_ENGINE(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj), chime_ibus_engine_get_type(), ChimeIbusEngine))
#define CHIME_IS_IBUS_ENGINE(obj) \
    (G_TYPE_CHECK_INSTANCE_TYPE((obj), chime_ibus_engine_get_type()))

namespace {

void unrefEngine(gpointer data) {
    if (data != nullptr) {
        g_object_unref(data);
    }
}

void logWarn(const std::string &message) {
    g_warning("Chime IBus: %s", message.c_str());
}

void logInfo(const std::string &message) {
    g_message("Chime IBus: %s", message.c_str());
}

// Added in IBus 1.5.34; distros such as Ubuntu 24.04 ship IBus 1.5.29. The hint value is
// stable across the 1.5 series.
#ifndef IBUS_INPUT_HINT_HIDDEN_TEXT
#define IBUS_INPUT_HINT_HIDDEN_TEXT (1U << 12)
#endif

bool isSecureContent(guint purpose, guint hints) {
    return purpose == IBUS_INPUT_PURPOSE_PASSWORD || purpose == IBUS_INPUT_PURPOSE_PIN ||
           (hints & IBUS_INPUT_HINT_HIDDEN_TEXT) != 0U;
}

bool hasSurroundingCapability(const ChimeIbusEngine::State &state, const IBusEngine *engine) {
    const guint caps = state.client_capabilities != 0U ? state.client_capabilities
                                                       : engine->client_capabilities;
    return (caps & IBUS_CAP_SURROUNDING_TEXT) != 0U;
}

void cancelAuxClear(ChimeIbusEngine::State &state) {
    if (state.aux_source != 0U) {
        g_source_remove(state.aux_source);
        state.aux_source = 0U;
    }
}

gboolean clearAuxCallback(gpointer data) {
    auto *self = CHIME_IBUS_ENGINE(data);
    if (self == nullptr || self->state == nullptr) {
        return G_SOURCE_REMOVE;
    }
    self->state->aux_source = 0U;
    ibus_engine_hide_auxiliary_text(IBUS_ENGINE(self));
    return G_SOURCE_REMOVE;
}

void hideAux(ChimeIbusEngine *self) {
    cancelAuxClear(*self->state);
    ibus_engine_hide_auxiliary_text(IBUS_ENGINE(self));
}

chime::VoicePhysicalKey voicePhysicalKey(guint keyval) {
    switch (keyval) {
    case IBUS_KEY_Shift_L:
        return chime::VoicePhysicalKey::ShiftLeft;
    case IBUS_KEY_Shift_R:
        return chime::VoicePhysicalKey::ShiftRight;
    case IBUS_KEY_Control_L:
        return chime::VoicePhysicalKey::ControlLeft;
    case IBUS_KEY_Control_R:
        return chime::VoicePhysicalKey::ControlRight;
    case IBUS_KEY_Alt_L:
    case IBUS_KEY_Meta_L:
        return chime::VoicePhysicalKey::AltLeft;
    case IBUS_KEY_Alt_R:
    case IBUS_KEY_Meta_R:
        return chime::VoicePhysicalKey::AltRight;
    default:
        return chime::VoicePhysicalKey::Other;
    }
}

void showAux(ChimeIbusEngine *self, const std::string &text) {
    cancelAuxClear(*self->state);
    ibus_engine_update_auxiliary_text(
        IBUS_ENGINE(self), ibus_text_new_from_string(text.c_str()), TRUE);
    // Auto-hide status/autocorrect toasts after a short delay when no newer response supersedes
    // them.
    self->state->aux_source = g_timeout_add_full(
        G_PRIORITY_DEFAULT, 1600, clearAuxCallback, g_object_ref(self), unrefEngine);
}

void clearUi(ChimeIbusEngine *self) {
    auto *engine = IBUS_ENGINE(self);
    ibus_engine_hide_preedit_text(engine);
    ibus_engine_hide_lookup_table(engine);
    hideAux(self);
}

void cancelFallbackPoll(ChimeIbusEngine::State &state) {
    if (state.fallback_source != 0U) {
        g_source_remove(state.fallback_source);
        state.fallback_source = 0U;
    }
}

void showVoiceStatus(ChimeIbusEngine *self, const std::string &text) {
    if (text.empty()) {
        return;
    }
    auto &state = *self->state;
    const glong char_count = g_utf8_strlen(text.c_str(), -1);
    ibus_engine_update_preedit_text(IBUS_ENGINE(self),
                                    ibus_text_new_from_string(text.c_str()),
                                    static_cast<guint>(std::max<glong>(0, char_count)), TRUE);
    state.voice_ui_shown = true;
}

void clearVoiceStatus(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (!state.voice_ui_shown) {
        return;
    }
    ibus_engine_hide_preedit_text(IBUS_ENGINE(self));
    state.voice_ui_shown = false;
}

void stopVoiceIfActive(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (state.voice_host && state.voice_host->active()) {
        state.voice_host->cancel();
    }
    clearVoiceStatus(self);
}

void drainVoiceEvents(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (!state.voice_host) {
        return;
    }
    for (const auto &event : state.voice_host->drainEvents()) {
        switch (event.kind) {
        case chime::VoiceHostEventKind::Status:
            showVoiceStatus(self, event.text);
            break;
        case chime::VoiceHostEventKind::Preview:
            showVoiceStatus(self, event.text);
            break;
        case chime::VoiceHostEventKind::Commit:
            clearVoiceStatus(self);
            if (state.has_focus && !event.text.empty()) {
                ibus_engine_commit_text(
                    IBUS_ENGINE(self), ibus_text_new_from_string(event.text.c_str()));
            }
            break;
        case chime::VoiceHostEventKind::Error:
            clearVoiceStatus(self);
            if (!event.text.empty()) {
                showAux(self, event.text);
            }
            break;
        case chime::VoiceHostEventKind::Idle:
            clearVoiceStatus(self);
            break;
        }
    }
}

gboolean voiceDrainIdle(gpointer data) {
    auto *self = CHIME_IBUS_ENGINE(data);
    if (self == nullptr || self->state == nullptr || !*self->state->alive) {
        return G_SOURCE_REMOVE;
    }
    drainVoiceEvents(self);
    return G_SOURCE_REMOVE;
}

void scheduleVoiceDrain(ChimeIbusEngine *self) {
    if (self == nullptr || self->state == nullptr || !*self->state->alive) {
        return;
    }
    // Called from the voice worker thread; always enqueue an idle so no wakeup can be lost.
    // Coalescing through a shared source id would race with `voiceDrainIdle` on the main thread.
    g_idle_add_full(G_PRIORITY_DEFAULT, voiceDrainIdle, g_object_ref(self), unrefEngine);
}

void destroySession(ChimeIbusEngine::State &state) {
    if (state.bridge && state.session_ready && state.session_id != 0U) {
        state.bridge->destroySession(state.session_id);
    }
    state.session_id = 0;
    state.session_ready = false;
}

bool ensureSession(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (state.session_ready) {
        return true;
    }
    if (!state.bridge || !state.bridge->valid()) {
        return false;
    }
    const std::uint64_t id = state.bridge->createSession(state.client_program);
    if (id == 0U) {
        logWarn("chime_session_create failed: " + state.bridge->lastError());
        return false;
    }
    state.session_id = id;
    state.session_ready = true;
    state.modifier.setRule(state.toggle_rule);
    state.bridge->setSecureInput(state.secure_input);
    if (state.surrounding_valid) {
        state.bridge->syncContextFromSurrounding(state.session_id, state.surrounding_text,
                                                 state.surrounding_cursor);
    }
    return true;
}

void resetSession(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (state.bridge && state.session_ready) {
        state.bridge->resetSession(state.session_id);
    }
    state.modifier.reset();
    state.last_response = {};
}

void syncSurrounding(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (state.surrounding_valid && state.bridge && state.session_ready) {
        state.bridge->syncContextFromSurrounding(state.session_id, state.surrounding_text,
                                                 state.surrounding_cursor);
    }
}

void rememberConfigMtime(ChimeIbusEngine::State &state) {
    const std::string path = configFilePath();
    if (path.empty()) {
        state.config_mtime_known = false;
        return;
    }
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) {
        state.config_mtime_known = false;
        return;
    }
    state.config_mtime = mtime;
    state.config_mtime_known = true;
}

void maybeReloadConfig(ChimeIbusEngine::State &state) {
    if (!state.bridge || !state.bridge->valid()) {
        return;
    }
    const std::string path = configFilePath();
    if (path.empty()) {
        return;
    }
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) {
        return;
    }
    if (!state.config_mtime_known) {
        state.config_mtime = mtime;
        state.config_mtime_known = true;
        return;
    }
    if (mtime == state.config_mtime) {
        return;
    }
    state.config_mtime = mtime;
    state.bridge->reloadAssets();
    state.toggle_rule = state.bridge->getConfigString("english_toggle_key", "both_shift");
    state.modifier.setRule(state.toggle_rule);
    logInfo("reloaded config.toml");
}

void applyResponse(ChimeIbusEngine *self, const EngineResponse &response, bool announce) {
    auto &state = *self->state;
    auto *engine = IBUS_ENGINE(self);
    state.last_response = response;

    if (!response.committed_text.empty()) {
        if (response.replace_prev_chars > 0U) {
            const auto n = response.replace_prev_chars;
            if (hasSurroundingCapability(state, engine)) {
                ibus_engine_delete_surrounding_text(engine, -static_cast<gint>(n),
                                                    static_cast<guint>(n));
            } else {
                // Fallback for clients without SurroundingText: synthesize Backspace events so
                // the previous word is removed before committing the replacement.
                for (std::size_t i = 0; i < n; ++i) {
                    ibus_engine_forward_key_event(engine, IBUS_KEY_BackSpace, 0, 0);
                    ibus_engine_forward_key_event(engine, IBUS_KEY_BackSpace, 0,
                                                  IBUS_RELEASE_MASK);
                }
            }
        }
        ibus_engine_commit_text(engine, ibus_text_new_from_string(response.committed_text.c_str()));
    }

    if (!response.preedit_text.empty()) {
        const glong char_count = g_utf8_strlen(response.preedit_text.c_str(), -1);
        ibus_engine_update_preedit_text(engine,
                                        ibus_text_new_from_string(response.preedit_text.c_str()),
                                        static_cast<guint>(std::max<glong>(0, char_count)), TRUE);
    } else {
        ibus_engine_hide_preedit_text(engine);
    }

    if (!response.candidates.empty()) {
        std::size_t visible_base = 0;
        std::size_t visible_count = response.candidates.size();
        std::size_t cursor_pos = response.highlighted_index;
        if (response.grid_expanded) {
            // Core expands the grid to up to 25 candidates (5 columns x 5 rows). IBus' lookup
            // table is linear (max page size 16), so show the currently highlighted 5-candidate
            // row with labels 1-5; digits map to the exact core grid cell.
            constexpr std::size_t kColumns = 5;
            const std::size_t row = response.highlighted_index / kColumns;
            visible_base = row * kColumns;
            if (visible_base >= response.candidates.size()) {
                visible_base = 0;
                visible_count = std::min(kColumns, response.candidates.size());
            } else {
                visible_count = std::min(kColumns, response.candidates.size() - visible_base);
            }
            cursor_pos = response.highlighted_index % kColumns;
        }
        visible_count = std::min<std::size_t>(visible_count, 16);
        cursor_pos = std::min(cursor_pos, visible_count > 0U ? visible_count - 1U : 0U);
        IBusLookupTable *table = ibus_lookup_table_new(static_cast<guint>(visible_count),
                                                      static_cast<guint>(cursor_pos), TRUE, FALSE);
        for (std::size_t i = 0; i < visible_count; ++i) {
            const std::string &text = response.candidates[visible_base + i].text;
            ibus_lookup_table_append_candidate(table, ibus_text_new_from_string(text.c_str()));
            const std::string label = std::to_string(i + 1);
            ibus_lookup_table_append_label(table, ibus_text_new_from_string(label.c_str()));
        }
        ibus_lookup_table_set_orientation(
            table, response.candidate_layout == "vertical" ? IBUS_ORIENTATION_VERTICAL
                                                           : IBUS_ORIENTATION_HORIZONTAL);
        ibus_engine_update_lookup_table(engine, table, TRUE);
    } else {
        ibus_engine_hide_lookup_table(engine);
    }

    if (!response.toast_override.empty()) {
        showAux(self, response.toast_override);
    } else if (announce && response.show_status_toast) {
        // Fcitx5 displays the status-area info toast on mode switches; mirror its Chinese/English
        // indicator through IBus auxiliary text.
        showAux(self, response.inline_english_mode ? "拼 (英)" : "拼 (中)");
    } else {
        hideAux(self);
    }
}

void pollAsyncRerank(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (!state.bridge || !state.session_ready) {
        return;
    }
    const EngineResponse response = state.bridge->pollAsyncRerank(state.session_id);
    if (state.has_focus && response.valid &&
        (response.handled || !response.committed_text.empty() ||
         !response.preedit_text.empty() || !response.candidates.empty())) {
        applyResponse(self, response, false);
    }
    if (!state.bridge->hasPendingAsyncWork(state.session_id)) {
        cancelFallbackPoll(state);
    }
}

gboolean fallbackPoll(gpointer data) {
    auto *self = CHIME_IBUS_ENGINE(data);
    if (self == nullptr || self->state == nullptr || !*self->state->alive) {
        return G_SOURCE_REMOVE;
    }
    self->state->fallback_source = 0U;
    pollAsyncRerank(self);
    if (self->state->bridge && self->state->session_ready &&
        self->state->bridge->hasPendingAsyncWork(self->state->session_id) &&
        self->state->fallback_source == 0U) {
        self->state->fallback_source = g_timeout_add_full(
            G_PRIORITY_DEFAULT, 100, fallbackPoll, g_object_ref(self), unrefEngine);
    }
    return G_SOURCE_REMOVE;
}

void scheduleFallbackPoll(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (state.fallback_source != 0U) {
        return;
    }
    state.fallback_source = g_timeout_add_full(G_PRIORITY_DEFAULT, 100, fallbackPoll,
                                               g_object_ref(self), unrefEngine);
}

gboolean wakePollIdle(gpointer data) {
    auto *self = CHIME_IBUS_ENGINE(data);
    if (self == nullptr || self->state == nullptr || !*self->state->alive) {
        return G_SOURCE_REMOVE;
    }
    pollAsyncRerank(self);
    if (self->state->bridge && self->state->session_ready &&
        self->state->bridge->hasPendingAsyncWork(self->state->session_id)) {
        scheduleFallbackPoll(self);
    }
    return G_SOURCE_REMOVE;
}

void scheduleWakePoll(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (!*state.alive) {
        return;
    }
    g_idle_add_full(G_PRIORITY_DEFAULT, wakePollIdle, g_object_ref(self), unrefEngine);
}

void toggleEnglish(ChimeIbusEngine *self) {
    auto &state = *self->state;
    if (!ensureSession(self) || !state.bridge) {
        return;
    }
    const EngineResponse response = state.bridge->toggleEnglish(state.session_id);
    if (!response.valid) {
        logWarn("toggleEnglish failed: " + state.bridge->lastError());
        return;
    }
    applyResponse(self, response, true);
}

void selectCandidate(ChimeIbusEngine *self, std::size_t page_relative_index) {
    auto &state = *self->state;
    if (!ensureSession(self) || !state.bridge) {
        return;
    }
    const EngineResponse response = state.bridge->selectCandidate(state.session_id,
                                                                  page_relative_index);
    if (!response.valid) {
        logWarn("selectCandidate failed: " + state.bridge->lastError());
        return;
    }
    applyResponse(self, response, false);
}

void selectCandidateGlobal(ChimeIbusEngine *self, std::size_t global_index) {
    auto &state = *self->state;
    if (!ensureSession(self) || !state.bridge) {
        return;
    }
    const EngineResponse response = state.bridge->selectCandidateGlobal(state.session_id,
                                                                        global_index);
    if (!response.valid) {
        logWarn("selectCandidateGlobal failed: " + state.bridge->lastError());
        return;
    }
    applyResponse(self, response, false);
}

gboolean ibusProcessKeyEvent(IBusEngine *engine, guint keyval, guint keycode, guint state) {
    (void)keycode;
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return FALSE;
    }
    auto &st = *self->state;
    maybeReloadConfig(st);
    if (st.secure_input) {
        return FALSE;
    }

    const bool release = (state & IBUS_RELEASE_MASK) != 0U;

    if (st.voice_host) {
        const auto vk = voicePhysicalKey(keyval);
        if (vk != chime::VoicePhysicalKey::Other && st.voice_host->handleHotkey(vk, !release)) {
            return TRUE;
        }
        if (st.voice_host->active()) {
            if (!release && keyval == IBUS_KEY_Escape) {
                st.voice_host->cancel();
            }
            return TRUE;
        }
    }

    if (const auto modifier = chime::ibus::modifierKey(keyval)) {
        if (!ensureSession(self)) {
            return FALSE;
        }
        ModifierEvent event;
        event.pressed = !release;
        event.shift_down = (state & IBUS_SHIFT_MASK) != 0U;
        event.control_down = (state & IBUS_CONTROL_MASK) != 0U;
        event.alt_or_super_down = (state & (IBUS_MOD1_MASK | IBUS_SUPER_MASK | IBUS_META_MASK)) !=
                                  0U;
        event.uptime_seconds = monotonicNowSeconds();
        if (st.modifier.process(*modifier, event)) {
            toggleEnglish(self);
        }
        // Never consume modifier events; let the client receive them normally.
        return FALSE;
    }

    if (release) {
        return FALSE;
    }
    if (!ensureSession(self) || !st.bridge) {
        return FALSE;
    }
    syncSurrounding(self);
    st.modifier.noteNonModifierActivity();

    // Ctrl + . toggles Chinese/ASCII punctuation (Swift `isControlPeriod` parity).
    if ((state & IBUS_CONTROL_MASK) != 0U &&
        (state & (IBUS_MOD1_MASK | IBUS_SUPER_MASK | IBUS_META_MASK)) == 0U &&
        chime::ibus::isPeriodKey(keyval)) {
        const EngineResponse response = st.bridge->togglePunctuation(st.session_id);
        if (response.valid) {
            applyResponse(self, response, true);
            return TRUE;
        }
        return FALSE;
    }

    chime::ibus::MappedKey mapped;
    if (!chime::ibus::mapKey(keyval, state, &mapped)) {
        return FALSE;
    }

    chime::KeySpec spec;
    spec.ascii = mapped.ascii;
    spec.key_code = mapped.key_code;
    spec.shift = (state & IBUS_SHIFT_MASK) != 0U;
    spec.has_command_or_ctrl = (state & (IBUS_CONTROL_MASK | IBUS_MOD1_MASK | IBUS_SUPER_MASK |
                                         IBUS_META_MASK)) != 0U;
    spec.secure_input = st.secure_input;

    const bool plainTab = !spec.shift && !spec.has_command_or_ctrl && keyval == IBUS_KEY_Tab;
    const bool wasComposing =
        !st.last_response.preedit_text.empty() || !st.last_response.candidates.empty();

    const EngineResponse response = st.bridge->processKey(st.session_id, spec);
    if (!response.valid) {
        logWarn("processKey failed: " + st.bridge->lastError());
        return FALSE;
    }

    if (plainTab && !wasComposing && response.handled && !response.committed_text.empty() &&
        response.preedit_text.empty() && response.candidates.empty()) {
        // Linux has no ghost preview yet; consume the engine's hidden suggestion but let the
        // original Tab pass through to the application instead of silently inserting text.
        return FALSE;
    }

    const bool visible = response.handled || !response.committed_text.empty() ||
                         !response.preedit_text.empty() || !response.candidates.empty();
    if (visible) {
        applyResponse(self, response, false);
    }
    if (st.bridge->hasPendingAsyncWork(st.session_id)) {
        scheduleFallbackPoll(self);
    }
    return response.handled ? TRUE : FALSE;
}

void ibusFocusIn(IBusEngine *engine) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    state.has_focus = true;
    maybeReloadConfig(state);
    stopVoiceIfActive(self);
    if (!ensureSession(self)) {
        clearUi(self);
        return;
    }
    resetSession(self);
    clearUi(self);
    state.bridge->setSecureInput(state.secure_input);
    if (state.secure_input) {
        resetSession(self);
        clearUi(self);
        return;
    }
    syncSurrounding(self);
}

void ibusFocusOut(IBusEngine *engine) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    state.has_focus = false;
    stopVoiceIfActive(self);
    resetSession(self);
    cancelFallbackPoll(state);
    clearUi(self);
}

void ibusReset(IBusEngine *engine) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    stopVoiceIfActive(self);
    resetSession(self);
    clearUi(self);
}

void ibusEnable(IBusEngine *engine) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    state.enabled = true;
    // Tell the input context that Chime utilizes surrounding text.
    ibus_engine_get_surrounding_text(engine, nullptr, nullptr, nullptr);
    resetSession(self);
    clearUi(self);
}

void ibusDisable(IBusEngine *engine) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    state.enabled = false;
    state.has_focus = false;
    stopVoiceIfActive(self);
    resetSession(self);
    cancelFallbackPoll(state);
    clearUi(self);
}

void ibusSetCapabilities(IBusEngine *engine, guint caps) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    self->state->client_capabilities = caps;
}

void ibusSetSurroundingText(IBusEngine *engine, IBusText *text, guint cursor_index,
                            guint /*anchor_pos*/) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    if (text == nullptr || text->text == nullptr) {
        state.surrounding_valid = false;
        state.surrounding_text.clear();
        state.surrounding_cursor = 0;
        return;
    }
    state.surrounding_valid = true;
    state.surrounding_text = text->text;
    state.surrounding_cursor = cursor_index;
    syncSurrounding(self);
}

void ibusSetContentType(IBusEngine *engine, guint purpose, guint hints) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    state.purpose = purpose;
    state.hints = hints;
    const bool secure = isSecureContent(purpose, hints);
    state.secure_input = secure;
    if (state.bridge) {
        state.bridge->setSecureInput(secure);
    }
    if (secure) {
        stopVoiceIfActive(self);
        resetSession(self);
        clearUi(self);
        return;
    }
    if (state.has_focus) {
        if (ensureSession(self)) {
            syncSurrounding(self);
        }
    }
}

void ibusCandidateClicked(IBusEngine *engine, guint index, guint button, guint state) {
    (void)button;
    (void)state;
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    const auto &last = self->state->last_response;
    if (last.candidates.empty()) {
        return;
    }
    if (last.grid_expanded) {
        constexpr std::size_t kColumns = 5;
        constexpr std::size_t kGridPageSize = kColumns * kColumns;
        const std::size_t row = last.highlighted_index / kColumns;
        const std::size_t global =
            last.page_index * kGridPageSize + row * kColumns + index;
        if (global < last.page_index * kGridPageSize + last.candidates.size()) {
            selectCandidateGlobal(self, global);
        }
    } else if (index < last.candidates.size()) {
        selectCandidate(self, index);
    }
}

void ibusFocusInId(IBusEngine *engine, const gchar * /*object_path*/, const gchar *client) {
    auto *self = CHIME_IBUS_ENGINE(engine);
    if (self == nullptr || self->state == nullptr) {
        return;
    }
    auto &state = *self->state;
    const std::string program = (client != nullptr && *client != '\0')
                                    ? std::string(client)
                                    : std::string("ibus");
    if (program == state.client_program) {
        return;
    }
    state.client_program = program;
    if (state.session_ready) {
        destroySession(state);
        if (state.has_focus) {
            ensureSession(self);
        }
    }
}

void ibusFocusOutId(IBusEngine * /*engine*/, const gchar * /*object_path*/) {}

} // namespace

void chime_ibus_engine_init(ChimeIbusEngine *self) {
    self->state = new ChimeIbusEngine::State();
    auto &state = *self->state;
    state.engine = self;
    state.bridge = ChimeBridge::createDefault(findResourcesDir());
    const std::string resourcesDir = findResourcesDir();
    if (resourcesDir.empty()) {
        logWarn("core.imedict not found (install it to " + defaultResourcesDir() +
                " or set CHIME_RESOURCES_DIR); using tiny built-in test lexicon");
    } else {
        logInfo("using resources dir " + resourcesDir);
    }
    if (!state.bridge || !state.bridge->valid()) {
        logWarn("failed to initialize chime engine");
        return;
    }
    state.toggle_rule = state.bridge->getConfigString("english_toggle_key", "both_shift");
    rememberConfigMtime(state);

    std::weak_ptr<bool> weakAlive = state.alive;
    state.bridge->registerWakeCallback([self, weakAlive]() {
        auto live = weakAlive.lock();
        if (!live || !*live) {
            return;
        }
        scheduleWakePoll(self);
    });
    std::weak_ptr<bool> voiceAlive = state.alive;
    state.voice_host = std::make_unique<chime::ChimeVoiceHost>(
        state.bridge.get(), [self, voiceAlive]() {
            auto live = voiceAlive.lock();
            if (!live || !*live) {
                return;
            }
            scheduleVoiceDrain(self);
        });
}

void chime_ibus_engine_finalize(GObject *object) {
    auto *self = CHIME_IBUS_ENGINE(object);
    if (self->state != nullptr) {
        auto &state = *self->state;
        *state.alive = false;
        if (state.voice_host) {
            state.voice_host->shutdown();
            state.voice_host.reset();
        }
        cancelFallbackPoll(state);
        cancelAuxClear(state);
        if (state.bridge) {
            state.bridge->registerWakeCallback(nullptr);
        }
        destroySession(state);
        state.bridge.reset();
        state.engine = nullptr;
        delete self->state;
        self->state = nullptr;
    }
    G_OBJECT_CLASS(chime_ibus_engine_parent_class)->finalize(object);
}

void chime_ibus_engine_class_init(ChimeIbusEngineClass *klass) {
    GObjectClass *object_class = G_OBJECT_CLASS(klass);
    object_class->finalize = chime_ibus_engine_finalize;
    auto *engine_class = IBUS_ENGINE_CLASS(klass);
    engine_class->process_key_event = ibusProcessKeyEvent;
    engine_class->focus_in = ibusFocusIn;
    engine_class->focus_out = ibusFocusOut;
    engine_class->reset = ibusReset;
    engine_class->enable = ibusEnable;
    engine_class->disable = ibusDisable;
    engine_class->set_capabilities = ibusSetCapabilities;
    engine_class->set_surrounding_text = ibusSetSurroundingText;
    engine_class->set_content_type = ibusSetContentType;
    engine_class->candidate_clicked = ibusCandidateClicked;
    engine_class->focus_in_id = ibusFocusInId;
    engine_class->focus_out_id = ibusFocusOutId;
}

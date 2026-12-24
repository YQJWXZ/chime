#pragma once

#include "chime_bridge.hpp"
#include "chime_voice_host.hpp"

#include <fcitx-utils/trackableobject.h>
#include <fcitx/addoninstance.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/instance.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace fcitx {
class InputContext;
class InputContextEvent;
class InputMethodEntry;
class KeyEvent;
struct EventSourceTime;
} // namespace fcitx

namespace chime {

/// Per-InputContext state held inside a Fcitx5 `InputContextProperty`.
struct ChimeICState : fcitx::InputContextProperty {
    std::uint64_t session_id = 0;
    bool session_ready = false;
    bool client_preedit_shown = false;
    ModifierTapState modifier;
    EngineResponse last_response;
};

} // namespace chime

/// Fcitx5 input method addon backed by the platform-neutral `chime-ffi` C ABI.
class ChimeAddon final : public fcitx::InputMethodEngineV2 {
public:
    explicit ChimeAddon(fcitx::Instance *instance);
    ~ChimeAddon() override;

    ChimeAddon(const ChimeAddon &) = delete;
    ChimeAddon &operator=(const ChimeAddon &) = delete;

    void keyEvent(const fcitx::InputMethodEntry &entry, fcitx::KeyEvent &keyEvent) override;
    void activate(const fcitx::InputMethodEntry &entry,
                  fcitx::InputContextEvent &event) override;
    void deactivate(const fcitx::InputMethodEntry &entry,
                    fcitx::InputContextEvent &event) override;
    void reset(const fcitx::InputMethodEntry &entry,
               fcitx::InputContextEvent &event) override;
    std::string subMode(const fcitx::InputMethodEntry &entry,
                        fcitx::InputContext &inputContext) override;

    /// Called by candidate words when the user clicks a candidate.
    void selectCandidate(fcitx::InputContext *inputContext, std::size_t page_relative_index);
    /// Selects a candidate by its global index (used by the paged 5x5 grid view).
    void selectCandidateGlobal(fcitx::InputContext *inputContext, std::size_t global_index);

private:
    chime::ChimeICState *ensureState(fcitx::InputContext *ic);
    void destroySessionForContext(fcitx::InputContext *ic);
    void syncContextFromIC(fcitx::InputContext *ic, chime::ChimeICState *state);
    void applyResponse(fcitx::InputContext *ic, chime::ChimeICState *state,
                       const chime::EngineResponse &response, bool announce);
    void clearPanel(fcitx::InputContext *ic);
    void toggleEnglish(fcitx::InputContext *ic, chime::ChimeICState *state);
    bool pollAsyncForAllContexts();
    void scheduleAsyncPoll();
    void startLegacyPollTimer();
    void maybeReloadConfig();
    void rememberConfigMtime();
    void drainVoiceEvents();
    void showVoiceStatus(fcitx::InputContext *ic, const std::string &text);
    void clearVoiceStatus(fcitx::InputContext *ic);
    void showVoiceError(fcitx::InputContext *ic, const std::string &text);
    void showAuxToast(fcitx::InputContext *ic, const std::string &text,
                      std::uint64_t durationUs = 1'600'000);
    void clearAuxToast(fcitx::InputContext *ic);

    fcitx::Instance *instance_ = nullptr;
    std::unique_ptr<chime::ChimeBridge> bridge_;
    std::unique_ptr<chime::ChimeVoiceHost> voice_host_;
    fcitx::InputContext *voice_ic_ = nullptr;
    bool voice_ui_shown_ = false;
    bool voice_notice_shown_ = false;
    fcitx::InputContext *aux_toast_ic_ = nullptr;
    std::unique_ptr<fcitx::EventSourceTime> aux_toast_timer_;
    std::string toggle_rule_ = "both_shift";
    std::filesystem::file_time_type config_mtime_{};
    bool config_mtime_known_ = false;
    fcitx::SimpleInputContextPropertyFactory<chime::ChimeICState> state_factory_;
    std::shared_ptr<bool> alive_ = std::make_shared<bool>(true);
    std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>> destroyed_watcher_;
    std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>> capability_watcher_;
#if !defined(CHIME_FCITX5_HAS_EVENT_DISPATCHER)
    std::unique_ptr<fcitx::EventSourceTime> legacy_poll_timer_;
#endif
};

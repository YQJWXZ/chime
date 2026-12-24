#include "chime_addon.hpp"

#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/event.h>
#include <fcitx-utils/key.h>
#include <fcitx-utils/keysym.h>
#include <fcitx-utils/log.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/event.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputmethodentry.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>
#include <fcitx/text.h>
#include <fcitx/userinterface.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using chime::ChimeICState;

double monotonicNowSeconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

#if !defined(CHIME_FCITX5_HAS_EVENT_DISPATCHER)
// Fcitx5 < 5.1.9 lacks a cross-thread EventDispatcher; poll the main loop while async work is
// active instead. The interval is only paid during reranker/voice work, never at idle.
constexpr std::uint64_t kLegacyPollIntervalUs = 25'000;
#endif

bool isSecureField(const fcitx::CapabilityFlags &flags) {
    return flags.testAny(fcitx::CapabilityFlag::PasswordOrSensitive);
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

/// Locates a directory containing `core.imedict` for `chime_engine_new_default`.
/// Order: `CHIME_RESOURCES_DIR`, the installed share dir, then the user XDG data dir.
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

/// Input method virtual key code mapping onto the macOS codes consumed by
/// `chime_core::VirtualKey::from_code`.
std::uint16_t specialKeyCode(fcitx::KeySym sym) {
    switch (sym) {
    case FcitxKey_BackSpace:
    case FcitxKey_Delete:
        return 0x33;
    case FcitxKey_Return:
    case FcitxKey_KP_Enter:
        return 0x24;
    case FcitxKey_Tab:
        return 0x30;
    case FcitxKey_Escape:
        return 0x35;
    case FcitxKey_Prior:
        return 0x74;
    case FcitxKey_Next:
        return 0x79;
    case FcitxKey_Left:
        return 0x7B;
    case FcitxKey_Right:
        return 0x7C;
    case FcitxKey_Down:
        return 0x7D;
    case FcitxKey_Up:
        return 0x7E;
    default:
        return 0;
    }
}

struct MappedKey {
    std::uint8_t ascii = 0;
    std::uint16_t key_code = 0;
};

bool mapKey(const fcitx::Key &key, const fcitx::Key &rawKey, fcitx::KeyStates states,
            MappedKey *out) {
    const fcitx::KeySym sym = key.sym();
    const fcitx::KeySym rawSym = rawKey.sym();

    if (sym == FcitxKey_space || rawSym == FcitxKey_space) {
        out->ascii = ' ';
        out->key_code = 0x31;
        return true;
    }

    std::uint16_t code = specialKeyCode(sym);
    if (code == 0) {
        code = specialKeyCode(rawSym);
    }
    if (code != 0) {
        out->ascii = 0;
        out->key_code = code;
        return true;
    }

    std::uint32_t unicode = fcitx::Key::keySymToUnicode(sym);
    if (unicode == 0) {
        unicode = fcitx::Key::keySymToUnicode(rawSym);
    }
    if (unicode == 0) {
        if (sym >= FcitxKey_KP_0 && sym <= FcitxKey_KP_9) {
            unicode = static_cast<std::uint32_t>('0' + (sym - FcitxKey_KP_0));
        } else if (rawSym >= FcitxKey_KP_0 && rawSym <= FcitxKey_KP_9) {
            unicode = static_cast<std::uint32_t>('0' + (rawSym - FcitxKey_KP_0));
        }
    }
    if (unicode >= 0x20 && unicode <= 0x7E) {
        auto ascii = static_cast<std::uint8_t>(unicode);
        // Match macOS `characters` bytes: Shift + letter yields the uppercase ASCII byte.
        if (states.test(fcitx::KeyState::Shift) && ascii >= 'a' && ascii <= 'z') {
            ascii = static_cast<std::uint8_t>(ascii - 32);
        }
        out->ascii = ascii;
        out->key_code = 0;
        return true;
    }
    return false;
}

std::optional<chime::ModifierKey> modifierKey(const fcitx::Key &key, const fcitx::Key &rawKey) {
    const fcitx::KeySym sym = key.sym();
    const fcitx::KeySym rawSym = rawKey.sym();
    auto classify = [](fcitx::KeySym value) -> std::optional<chime::ModifierKey> {
        switch (value) {
        case FcitxKey_Shift_L:
            return chime::ModifierKey::ShiftLeft;
        case FcitxKey_Shift_R:
            return chime::ModifierKey::ShiftRight;
        case FcitxKey_Control_L:
            return chime::ModifierKey::ControlLeft;
        case FcitxKey_Control_R:
            return chime::ModifierKey::ControlRight;
        case FcitxKey_Caps_Lock:
            return chime::ModifierKey::CapsLock;
        default:
            return std::nullopt;
        }
    };
    if (auto result = classify(sym)) {
        return result;
    }
    return classify(rawSym);
}

chime::VoicePhysicalKey voiceModifierKey(const fcitx::Key &key, const fcitx::Key &rawKey) {
    const fcitx::KeySym sym = key.sym();
    const fcitx::KeySym rawSym = rawKey.sym();
    auto classify = [](fcitx::KeySym value) -> chime::VoicePhysicalKey {
        switch (value) {
        case FcitxKey_Shift_L:
            return chime::VoicePhysicalKey::ShiftLeft;
        case FcitxKey_Shift_R:
            return chime::VoicePhysicalKey::ShiftRight;
        case FcitxKey_Control_L:
            return chime::VoicePhysicalKey::ControlLeft;
        case FcitxKey_Control_R:
            return chime::VoicePhysicalKey::ControlRight;
        case FcitxKey_Alt_L:
        case FcitxKey_Meta_L:
            return chime::VoicePhysicalKey::AltLeft;
        case FcitxKey_Alt_R:
        case FcitxKey_Meta_R:
            return chime::VoicePhysicalKey::AltRight;
        default:
            return chime::VoicePhysicalKey::Other;
        }
    };
    const auto result = classify(sym);
    if (result != chime::VoicePhysicalKey::Other) {
        return result;
    }
    return classify(rawSym);
}

bool isPeriodKey(const fcitx::Key &key, const fcitx::Key &rawKey) {
    return key.sym() == FcitxKey_period || rawKey.sym() == FcitxKey_period;
}

/// Candidate word whose click/keyboard selection calls back into `ChimeAddon`.
class ChimeCandidateWord final : public fcitx::CandidateWord {
public:
    ChimeCandidateWord(fcitx::Text text, std::function<void(fcitx::InputContext *)> onSelect)
        : fcitx::CandidateWord(std::move(text)), on_select_(std::move(onSelect)) {}

    void select(fcitx::InputContext *inputContext) const override {
        if (on_select_) {
            on_select_(inputContext);
        }
    }

private:
    std::function<void(fcitx::InputContext *)> on_select_;
};

} // namespace

ChimeAddon::ChimeAddon(fcitx::Instance *instance)
    : instance_(instance), bridge_(chime::ChimeBridge::createDefault(findResourcesDir())) {
    const std::string resourcesDir = findResourcesDir();
    if (resourcesDir.empty()) {
        FCITX_WARN() << "Chime: core.imedict not found (install it to "
                     << defaultResourcesDir()
                     << " or set CHIME_RESOURCES_DIR); using tiny built-in test lexicon";
    } else {
        FCITX_INFO() << "Chime: using resources dir " << resourcesDir;
    }
    if (bridge_ && bridge_->valid()) {
        toggle_rule_ = bridge_->getConfigString("english_toggle_key", "both_shift");
        rememberConfigMtime();
    } else {
        FCITX_WARN() << "Chime: failed to initialize chime engine";
    }

    instance_->inputContextManager().registerProperty("chime", &state_factory_);

#if defined(CHIME_FCITX5_HAS_EVENT_DISPATCHER)
    if (bridge_ && bridge_->valid()) {
        const std::weak_ptr<bool> weakAlive = alive_;
        bridge_->registerWakeCallback([this, weakAlive]() {
            auto live = weakAlive.lock();
            if (!live || !*live || instance_ == nullptr) {
                return;
            }
            instance_->eventDispatcher().schedule([this, weakAlive]() {
                auto scheduledLive = weakAlive.lock();
                if (!scheduledLive || !*scheduledLive) {
                    return;
                }
                pollAsyncForAllContexts();
            });
        });

        const std::weak_ptr<bool> voiceAlive = alive_;
        voice_host_ = std::make_unique<chime::ChimeVoiceHost>(
            bridge_.get(), [this, voiceAlive]() {
                auto live = voiceAlive.lock();
                if (!live || !*live || instance_ == nullptr) {
                    return;
                }
                instance_->eventDispatcher().schedule([this, voiceAlive]() {
                    auto scheduledLive = voiceAlive.lock();
                    if (!scheduledLive || !*scheduledLive) {
                        return;
                    }
                    drainVoiceEvents();
                });
            });
    }
#else
    if (bridge_ && bridge_->valid()) {
        // Fcitx5 < 5.1.9 has no cross-thread EventDispatcher. The worker only enqueues events;
        // key events start this main-loop polling timer, which drains rerank/voice results until
        // both are idle and then disables itself.
        voice_host_ = std::make_unique<chime::ChimeVoiceHost>(bridge_.get(), []() {});
        legacy_poll_timer_ = instance_->eventLoop().addTimeEvent(
            CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC) + kLegacyPollIntervalUs, 0,
            [this](fcitx::EventSourceTime *source, std::uint64_t) {
                if (!*alive_) {
                    return false;
                }
                drainVoiceEvents();
                const bool asyncPending = pollAsyncForAllContexts();
                const bool voiceActive = voice_host_ && voice_host_->active();
                if (asyncPending || voiceActive) {
                    source->setNextInterval(kLegacyPollIntervalUs);
                    source->setOneShot();
                    return true;
                }
                return false;
            });
        legacy_poll_timer_->setEnabled(false);
    }
#endif

    destroyed_watcher_ = instance_->watchEvent(
        fcitx::EventType::InputContextDestroyed, fcitx::EventWatcherPhase::Default,
        [this](fcitx::Event &event) {
            auto *ic = static_cast<fcitx::InputContextEvent &>(event).inputContext();
            if (ic) {
                if (ic == voice_ic_) {
                    if (voice_host_ && voice_host_->active()) {
                        voice_host_->cancel();
                    }
                    voice_ic_ = nullptr;
                    voice_ui_shown_ = false;
                    voice_notice_shown_ = false;
                }
                if (ic == aux_toast_ic_) {
                    aux_toast_ic_ = nullptr;
                    aux_toast_timer_.reset();
                }
                destroySessionForContext(ic);
            }
        });

    capability_watcher_ = instance_->watchEvent(
        fcitx::EventType::InputContextCapabilityChanged, fcitx::EventWatcherPhase::Default,
        [this](fcitx::Event &event) {
            auto *ic = static_cast<fcitx::InputContextEvent &>(event).inputContext();
            if (!ic || !bridge_) {
                return;
            }
            auto *state = static_cast<ChimeICState *>(ic->property("chime"));
            if (state && state->session_ready) {
                const bool secure = isSecureField(ic->capabilityFlags());
                bridge_->setSecureInput(secure);
                if (secure) {
                    if (ic == voice_ic_) {
                        if (voice_host_ && voice_host_->active()) {
                            voice_host_->cancel();
                        }
                        voice_ic_ = nullptr;
                        voice_ui_shown_ = false;
                        voice_notice_shown_ = false;
                    }
                    bridge_->resetSession(state->session_id);
                    state->modifier.reset();
                    state->last_response = {};
                    clearPanel(ic);
                } else {
                    syncContextFromIC(ic, state);
                }
            }
        });
}

ChimeAddon::~ChimeAddon() {
    *alive_ = false;
    aux_toast_timer_.reset();
#if !defined(CHIME_FCITX5_HAS_EVENT_DISPATCHER)
    legacy_poll_timer_.reset();
#endif
    destroyed_watcher_.reset();
    capability_watcher_.reset();
    if (voice_host_) {
        voice_host_->shutdown();
        voice_host_.reset();
    }
    if (bridge_) {
        bridge_->registerWakeCallback(nullptr);
    }
    bridge_.reset();
}

ChimeICState *ChimeAddon::ensureState(fcitx::InputContext *ic) {
    if (!ic) {
        return nullptr;
    }
    auto *state = ic->propertyFor(&state_factory_);
    if (!state || state->session_ready || !bridge_ || !bridge_->valid()) {
        return state;
    }
    const std::string program = ic->program().empty() ? std::string("unknown") : ic->program();
    const std::uint64_t sessionId = bridge_->createSession(program);
    if (sessionId == 0) {
        FCITX_WARN() << "Chime: chime_session_create failed: " << bridge_->lastError();
        return state;
    }
    state->session_id = sessionId;
    state->session_ready = true;
    state->modifier.setRule(toggle_rule_);
    syncContextFromIC(ic, state);
    bridge_->setSecureInput(isSecureField(ic->capabilityFlags()));
    return state;
}

void ChimeAddon::destroySessionForContext(fcitx::InputContext *ic) {
    if (!ic || !bridge_) {
        return;
    }
    auto *state = static_cast<ChimeICState *>(ic->property("chime"));
    if (state && state->session_ready) {
        bridge_->destroySession(state->session_id);
        state->session_ready = false;
        state->session_id = 0;
    }
}

void ChimeAddon::syncContextFromIC(fcitx::InputContext *ic, ChimeICState *state) {
    if (!ic || !state || !state->session_ready || !bridge_) {
        return;
    }
    const auto &surrounding = ic->surroundingText();
    if (!surrounding.isValid()) {
        return;
    }
    bridge_->syncContextFromSurrounding(state->session_id, surrounding.text(), surrounding.cursor());
}

void ChimeAddon::clearPanel(fcitx::InputContext *ic) {
    if (!ic) {
        return;
    }
    auto &panel = ic->inputPanel();
    panel.reset();
    auto *state = static_cast<ChimeICState *>(ic->property("chime"));
    if (state && state->client_preedit_shown) {
        panel.setClientPreedit(fcitx::Text());
        ic->updatePreedit();
        state->client_preedit_shown = false;
    }
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void ChimeAddon::applyResponse(fcitx::InputContext *ic, ChimeICState *state,
                               const chime::EngineResponse &response, bool announce) {
    if (!ic || !state) {
        return;
    }
    state->last_response = response;

    if (!response.committed_text.empty()) {
        if (response.replace_prev_chars > 0) {
            if (ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText)) {
                ic->deleteSurroundingText(-static_cast<int>(response.replace_prev_chars),
                                          static_cast<unsigned int>(response.replace_prev_chars));
            } else {
                // Fallback for clients without SurroundingText: synthesize Backspace events so
                // the previous word is removed before committing the replacement.
                const fcitx::Key backspace(FcitxKey_BackSpace);
                for (std::size_t i = 0; i < response.replace_prev_chars; ++i) {
                    ic->forwardKey(backspace, false);
                    ic->forwardKey(backspace, true);
                }
            }
        }
        ic->commitString(response.committed_text);
    }

    auto &panel = ic->inputPanel();
    panel.reset();

    fcitx::Text preedit;
    if (!response.preedit_text.empty()) {
        preedit = fcitx::Text(response.preedit_text);
        preedit.setCursor(static_cast<int>(response.preedit_text.size()));
        panel.setPreedit(preedit);
    }

    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
        panel.setClientPreedit(preedit);
        ic->updatePreedit();
        state->client_preedit_shown = !response.preedit_text.empty();
    } else if (state->client_preedit_shown) {
        panel.setClientPreedit(fcitx::Text());
        ic->updatePreedit();
        state->client_preedit_shown = false;
    }

    if (!response.candidates.empty()) {
        auto list = std::make_unique<fcitx::CommonCandidateList>();
        std::weak_ptr<bool> weakAlive = alive_;
        const std::size_t count = response.candidates.size();
        const std::size_t highlighted =
            std::min(response.highlighted_index, count - 1);
        if (response.grid_expanded) {
            // Core expands the grid to up to 25 candidates (5 columns x 5 rows). Fcitx's
            // built-in panel cannot draw a simultaneous grid, so show one 5-candidate row per
            // page with labels 1-5; digits and clicks map to the exact core grid cell.
            constexpr std::size_t kColumns = 5;
            constexpr std::size_t kGridPageSize = kColumns * kColumns;
            const std::size_t gridBase = response.page_index * kGridPageSize;
            list->setPageSize(static_cast<int>(kColumns));
            list->setLayoutHint(fcitx::CandidateLayoutHint::Horizontal);
            list->setLabels({"1", "2", "3", "4", "5"});
            for (std::size_t i = 0; i < count; ++i) {
                const std::string &text = response.candidates[i].text;
                list->append(std::make_unique<ChimeCandidateWord>(
                    fcitx::Text(text),
                    [this, weakAlive, globalIndex = gridBase + i](
                        fcitx::InputContext *context) {
                        auto live = weakAlive.lock();
                        if (!live || !*live || context == nullptr) {
                            return;
                        }
                        selectCandidateGlobal(context, globalIndex);
                    }));
            }
            const auto row = static_cast<int>(highlighted / kColumns);
            const auto column = static_cast<int>(highlighted % kColumns);
            list->setPage(row);
#if defined(CHIME_FCITX5_HAS_SET_CURSOR_INDEX)
            list->setCursorIndex(column);
#else
            // Fcitx5 < 5.1.9 has no page-relative setCursorIndex; use the global index
            // (row * page size + column) after selecting the row page.
            list->setGlobalCursorIndex(row * static_cast<int>(kColumns) + column);
#endif
        } else {
            const auto pageSize = static_cast<int>(count);
            list->setPageSize(pageSize);
            const bool vertical = response.candidate_layout == "vertical";
            list->setLayoutHint(vertical ? fcitx::CandidateLayoutHint::Vertical
                                         : fcitx::CandidateLayoutHint::Horizontal);
            std::vector<std::string> labels;
            labels.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                labels.push_back(std::to_string(i + 1));
            }
            list->setLabels(labels);
            for (int i = 0; i < pageSize; ++i) {
                const std::string &text = response.candidates[static_cast<std::size_t>(i)].text;
                list->append(std::make_unique<ChimeCandidateWord>(
                    fcitx::Text(text), [this, weakAlive, i](fcitx::InputContext *context) {
                        auto live = weakAlive.lock();
                        if (!live || !*live || context == nullptr) {
                            return;
                        }
                        selectCandidate(context, static_cast<std::size_t>(i));
                    }));
            }
            list->setPage(0);
#if defined(CHIME_FCITX5_HAS_SET_CURSOR_INDEX)
            list->setCursorIndex(static_cast<int>(highlighted));
#else
            list->setGlobalCursorIndex(static_cast<int>(highlighted));
#endif
        }
        panel.setCandidateList(std::move(list));
    }

    if (!response.toast_override.empty()) {
#if defined(CHIME_FCITX5_HAS_CUSTOM_IM_INFO)
        instance_->showCustomInputMethodInformation(ic, response.toast_override);
#else
        // Fcitx5 < 5.1.11 has no custom toast API; surface the actual autocorrect/undo hint in
        // the input panel's aux-up row with the same auto-hide behavior as the IBus frontend.
        showAuxToast(ic, response.toast_override);
#endif
    } else if (announce && response.show_status_toast) {
        instance_->showInputMethodInformation(ic);
    }

    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void ChimeAddon::toggleEnglish(fcitx::InputContext *ic, ChimeICState *state) {
    if (!ic || !state || !state->session_ready || !bridge_) {
        return;
    }
    const auto response = bridge_->toggleEnglish(state->session_id);
    if (!response.valid) {
        FCITX_WARN() << "Chime: toggleEnglish failed: " << bridge_->lastError();
        return;
    }
    applyResponse(ic, state, response, true);
}

void ChimeAddon::selectCandidate(fcitx::InputContext *ic, std::size_t page_relative_index) {
    auto *state = ensureState(ic);
    if (!state || !state->session_ready || !bridge_) {
        return;
    }
    const auto response = bridge_->selectCandidate(state->session_id, page_relative_index);
    if (!response.valid) {
        FCITX_WARN() << "Chime: selectCandidate failed: " << bridge_->lastError();
        return;
    }
    applyResponse(ic, state, response, false);
}

void ChimeAddon::selectCandidateGlobal(fcitx::InputContext *ic, std::size_t global_index) {
    auto *state = ensureState(ic);
    if (!state || !state->session_ready || !bridge_) {
        return;
    }
    const auto response = bridge_->selectCandidateGlobal(state->session_id, global_index);
    if (!response.valid) {
        FCITX_WARN() << "Chime: selectCandidateGlobal failed: " << bridge_->lastError();
        return;
    }
    applyResponse(ic, state, response, false);
}

void ChimeAddon::showVoiceStatus(fcitx::InputContext *ic, const std::string &text) {
    if (!ic || text.empty()) {
        return;
    }
    auto &panel = ic->inputPanel();
    panel.reset();
    fcitx::Text preedit(text);
    preedit.setCursor(static_cast<int>(text.size()));
    panel.setPreedit(preedit);
    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
        panel.setClientPreedit(preedit);
        ic->updatePreedit();
    }
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    voice_ui_shown_ = true;
    voice_notice_shown_ = false;
}

void ChimeAddon::clearVoiceStatus(fcitx::InputContext *ic) {
    if (!ic) {
        voice_ui_shown_ = false;
        voice_notice_shown_ = false;
        return;
    }
    if (!voice_ui_shown_ && !voice_notice_shown_) {
        return;
    }
    auto &panel = ic->inputPanel();
    panel.reset();
    if (ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit)) {
        panel.setClientPreedit(fcitx::Text());
        ic->updatePreedit();
    }
    auto *state = static_cast<ChimeICState *>(ic->property("chime"));
    if (state) {
        state->client_preedit_shown = false;
    }
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    voice_ui_shown_ = false;
    voice_notice_shown_ = false;
}

void ChimeAddon::showAuxToast(fcitx::InputContext *ic, const std::string &text,
                              std::uint64_t durationUs) {
    if (!ic || text.empty()) {
        return;
    }
    auto &panel = ic->inputPanel();
    panel.setAuxUp(fcitx::Text(text));
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    aux_toast_ic_ = ic;
    aux_toast_timer_.reset();
    aux_toast_timer_ = instance_->eventLoop().addTimeEvent(
        CLOCK_MONOTONIC, fcitx::now(CLOCK_MONOTONIC) + durationUs, 0,
        [this, ic](fcitx::EventSourceTime *, std::uint64_t) {
            if (!*alive_) {
                return false;
            }
            if (aux_toast_ic_ == ic) {
                aux_toast_ic_ = nullptr;
                auto &panel = ic->inputPanel();
                panel.setAuxUp(fcitx::Text());
                ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
            }
            return false;
        });
    aux_toast_timer_->setOneShot();
}

void ChimeAddon::clearAuxToast(fcitx::InputContext *ic) {
    if (!ic || aux_toast_ic_ != ic) {
        return;
    }
    aux_toast_ic_ = nullptr;
    aux_toast_timer_.reset();
    auto &panel = ic->inputPanel();
    panel.setAuxUp(fcitx::Text());
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void ChimeAddon::showVoiceError(fcitx::InputContext *ic, const std::string &text) {
    if (!ic || text.empty()) {
        return;
    }
    clearVoiceStatus(ic);
    clearAuxToast(ic);
#if defined(CHIME_FCITX5_HAS_CUSTOM_IM_INFO)
    instance_->showCustomInputMethodInformation(ic, text);
#else
    // Older Fcitx5 releases cannot show a custom toast; use a slightly longer-lived aux-up
    // notice (cleared on the next key press as well) instead of occupying the client preedit.
    showAuxToast(ic, text, 3'000'000);
    voice_notice_shown_ = true;
#endif
}

void ChimeAddon::drainVoiceEvents() {
    if (!voice_host_) {
        return;
    }
    for (const auto &event : voice_host_->drainEvents()) {
        switch (event.kind) {
        case chime::VoiceHostEventKind::Status:
            if (voice_ic_ && !event.text.empty()) {
                showVoiceStatus(voice_ic_, event.text);
            }
            break;
        case chime::VoiceHostEventKind::Preview:
            if (voice_ic_ && !event.text.empty()) {
                showVoiceStatus(voice_ic_, event.text);
            }
            break;
        case chime::VoiceHostEventKind::Commit:
            if (voice_ic_ && !event.text.empty()) {
                auto *ic = voice_ic_;
                clearVoiceStatus(ic);
                ic->commitString(event.text);
            }
            break;
        case chime::VoiceHostEventKind::Error:
            if (voice_ic_ && !event.text.empty()) {
                showVoiceError(voice_ic_, event.text);
            }
            break;
        case chime::VoiceHostEventKind::Idle:
            if (voice_ic_) {
                clearVoiceStatus(voice_ic_);
            }
            break;
        }
    }
}

void ChimeAddon::keyEvent(const fcitx::InputMethodEntry & /*entry*/, fcitx::KeyEvent &keyEvent) {
    auto *ic = keyEvent.inputContext();
    if (!ic) {
        return;
    }
    maybeReloadConfig();
    const bool secure = isSecureField(ic->capabilityFlags());
    if (bridge_) {
        // The engine's host-level secure flag is global; refresh it for the focused client on
        // every key so leaving a password field does not keep normal input disabled.
        bridge_->setSecureInput(secure);
    }
    if (secure || ic->capabilityFlags().test(fcitx::CapabilityFlag::Disable)) {
        return;
    }
    const fcitx::Key key = keyEvent.key();
    const fcitx::Key rawKey = keyEvent.rawKey();
    const fcitx::KeyStates states = key.states();

    if (voice_host_) {
        if (voice_notice_shown_ && ic == voice_ic_ && !voice_host_->active()) {
            clearVoiceStatus(ic);
        }
        const auto voiceKey = voiceModifierKey(key, rawKey);
        if (voiceKey != chime::VoicePhysicalKey::Other) {
            if (!keyEvent.isRelease() && states.test(fcitx::KeyState::Repeat)) {
                if (voice_host_->active()) {
                    keyEvent.filterAndAccept();
                    return;
                }
            } else if (voice_host_->handleHotkey(voiceKey, !keyEvent.isRelease())) {
                if (!keyEvent.isRelease()) {
                    voice_ic_ = ic;
                }
                startLegacyPollTimer();
                keyEvent.filterAndAccept();
                return;
            }
        }
        if (voice_host_->active()) {
            if (!keyEvent.isRelease() &&
                (key.sym() == FcitxKey_Escape || rawKey.sym() == FcitxKey_Escape)) {
                voice_host_->cancel();
            }
            startLegacyPollTimer();
            keyEvent.filterAndAccept();
            return;
        }
    }

    if (const auto modifier = modifierKey(key, rawKey)) {
        if (!keyEvent.isRelease() && states.test(fcitx::KeyState::Repeat)) {
            return;
        }
        auto *state = ensureState(ic);
        if (!state) {
            return;
        }
        chime::ModifierEvent modifierEvent;
        modifierEvent.pressed = !keyEvent.isRelease();
        modifierEvent.shift_down = states.test(fcitx::KeyState::Shift);
        modifierEvent.control_down = states.test(fcitx::KeyState::Ctrl);
        modifierEvent.alt_or_super_down =
            states.test(fcitx::KeyState::Alt) || states.test(fcitx::KeyState::Super);
        modifierEvent.uptime_seconds = monotonicNowSeconds();
        if (state->modifier.process(*modifier, modifierEvent)) {
            toggleEnglish(ic, state);
        }
        // Never consume modifier events; let Fcitx forward them to the client normally.
        return;
    }

    if (keyEvent.isRelease()) {
        return;
    }

    auto *state = ensureState(ic);
    if (!state || !state->session_ready || !bridge_) {
        return;
    }

    syncContextFromIC(ic, state);
    state->modifier.noteNonModifierActivity();

    // Ctrl + . toggles Chinese/ASCII punctuation (Swift `isControlPeriod` parity).
    if (states.test(fcitx::KeyState::Ctrl) && !states.test(fcitx::KeyState::Alt) &&
        !states.test(fcitx::KeyState::Super) && isPeriodKey(key, rawKey)) {
        const auto response = bridge_->togglePunctuation(state->session_id);
        if (response.valid) {
            applyResponse(ic, state, response, true);
            keyEvent.filterAndAccept();
        }
        return;
    }

    MappedKey mapped;
    if (!mapKey(key, rawKey, states, &mapped)) {
        return;
    }

    chime::KeySpec spec;
    spec.ascii = mapped.ascii;
    spec.key_code = mapped.key_code;
    spec.shift = states.test(fcitx::KeyState::Shift);
    spec.has_command_or_ctrl =
        states.test(fcitx::KeyState::Ctrl) || states.test(fcitx::KeyState::Alt) ||
        states.test(fcitx::KeyState::Super);
    spec.secure_input = isSecureField(ic->capabilityFlags());

    const bool plainTab = !states.test(fcitx::KeyState::Shift) &&
                          !states.test(fcitx::KeyState::Ctrl) &&
                          !states.test(fcitx::KeyState::Alt) &&
                          !states.test(fcitx::KeyState::Super) &&
                          (key.sym() == FcitxKey_Tab || rawKey.sym() == FcitxKey_Tab);
    const bool wasComposing = !state->last_response.preedit_text.empty() ||
                              !state->last_response.candidates.empty();

    const auto response = bridge_->processKey(state->session_id, spec);
    if (!response.valid) {
        FCITX_WARN() << "Chime: processKey failed: " << bridge_->lastError();
        return;
    }

    if (plainTab && !wasComposing && response.handled &&
        !response.committed_text.empty() && response.preedit_text.empty() &&
        response.candidates.empty()) {
        // Linux has no ghost preview yet; consume the engine's hidden suggestion but let the
        // original Tab pass through to the application instead of silently inserting text.
        FCITX_DEBUG() << "Chime: suppressed hidden Tab ghost completion";
        return;
    }

    const bool visible = response.handled || !response.committed_text.empty() ||
                         !response.preedit_text.empty() || !response.candidates.empty();
    if (visible) {
        applyResponse(ic, state, response, false);
    }
    if (response.handled) {
        keyEvent.filterAndAccept();
    }
    if (bridge_->hasPendingAsyncWork(state->session_id)) {
        scheduleAsyncPoll();
    }
}

void ChimeAddon::activate(const fcitx::InputMethodEntry & /*entry*/,
                          fcitx::InputContextEvent &event) {
    auto *ic = event.inputContext();
    if (!ic) {
        return;
    }
    maybeReloadConfig();
    auto *state = ensureState(ic);
    if (!state) {
        return;
    }
    if (state->session_ready && bridge_) {
        bridge_->resetSession(state->session_id);
    }
    state->modifier.reset();
    state->last_response = {};
    syncContextFromIC(ic, state);
    if (bridge_ && state->session_ready) {
        bridge_->setSecureInput(isSecureField(ic->capabilityFlags()));
    }
    clearPanel(ic);
}

void ChimeAddon::deactivate(const fcitx::InputMethodEntry & /*entry*/,
                            fcitx::InputContextEvent &event) {
    auto *ic = event.inputContext();
    if (!ic) {
        return;
    }
    if (voice_host_ && voice_host_->active()) {
        voice_host_->cancel();
    }
    if (ic == voice_ic_) {
        clearVoiceStatus(ic);
        voice_ic_ = nullptr;
    }
    auto *state = ensureState(ic);
    if (state && state->session_ready && bridge_) {
        bridge_->resetSession(state->session_id);
    }
    if (state) {
        state->modifier.reset();
        state->last_response = {};
    }
    clearPanel(ic);
}

void ChimeAddon::reset(const fcitx::InputMethodEntry & /*entry*/,
                       fcitx::InputContextEvent &event) {
    auto *ic = event.inputContext();
    if (!ic) {
        return;
    }
    if (voice_host_ && voice_host_->active()) {
        voice_host_->cancel();
    }
    if (ic == voice_ic_) {
        clearVoiceStatus(ic);
        voice_ic_ = nullptr;
    }
    auto *state = ensureState(ic);
    if (state && state->session_ready && bridge_) {
        bridge_->resetSession(state->session_id);
    }
    if (state) {
        state->modifier.reset();
        state->last_response = {};
    }
    clearPanel(ic);
}

std::string ChimeAddon::subMode(const fcitx::InputMethodEntry & /*entry*/,
                                fcitx::InputContext &inputContext) {
    auto *state = inputContext.propertyFor(&state_factory_);
    if (state && state->session_ready && state->last_response.inline_english_mode) {
        return "英";
    }
    return "中";
}

void ChimeAddon::rememberConfigMtime() {
    const std::string path = configFilePath();
    if (path.empty()) {
        config_mtime_known_ = false;
        return;
    }
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) {
        config_mtime_known_ = false;
        return;
    }
    config_mtime_ = mtime;
    config_mtime_known_ = true;
}

void ChimeAddon::maybeReloadConfig() {
    if (!bridge_ || !bridge_->valid()) {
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
    if (!config_mtime_known_) {
        config_mtime_ = mtime;
        config_mtime_known_ = true;
        return;
    }
    if (mtime == config_mtime_) {
        return;
    }
    config_mtime_ = mtime;
    bridge_->reloadAssets();
    toggle_rule_ = bridge_->getConfigString("english_toggle_key", "both_shift");
    instance_->inputContextManager().foreach([this](fcitx::InputContext *ic) {
        auto *state = ic ? ic->propertyFor(&state_factory_) : nullptr;
        if (state && state->session_ready) {
            state->modifier.setRule(toggle_rule_);
        }
        return true;
    });
    FCITX_INFO() << "Chime: reloaded config.toml";
}

void ChimeAddon::startLegacyPollTimer() {
#if !defined(CHIME_FCITX5_HAS_EVENT_DISPATCHER)
    if (!legacy_poll_timer_ || legacy_poll_timer_->isEnabled()) {
        return;
    }
    legacy_poll_timer_->setNextInterval(kLegacyPollIntervalUs);
    legacy_poll_timer_->setOneShot();
#endif
}

void ChimeAddon::scheduleAsyncPoll() {
    if (!instance_ || !bridge_) {
        return;
    }
#if defined(CHIME_FCITX5_HAS_EVENT_DISPATCHER)
    std::weak_ptr<bool> weakAlive = alive_;
    instance_->eventDispatcher().schedule([this, weakAlive]() {
        auto live = weakAlive.lock();
        if (!live || !*live) {
            return;
        }
        pollAsyncForAllContexts();
    });
#else
    // Fcitx5 < 5.1.9 has no cross-thread EventDispatcher; poll from the main-loop timer until
    // the worker queue is drained.
    startLegacyPollTimer();
#endif
}

bool ChimeAddon::pollAsyncForAllContexts() {
    if (!instance_ || !bridge_) {
        return false;
    }
    bool pending = false;
    instance_->inputContextManager().foreach([this, &pending](fcitx::InputContext *ic) {
        if (!ic || !ic->hasFocus()) {
            return true;
        }
        auto *state = ic->propertyFor(&state_factory_);
        if (!state || !state->session_ready) {
            return true;
        }
        if (!bridge_->hasPendingAsyncWork(state->session_id)) {
            return true;
        }
        const auto response = bridge_->pollAsyncRerank(state->session_id);
        if (response.valid &&
            (response.handled || !response.committed_text.empty() ||
             !response.preedit_text.empty() || !response.candidates.empty())) {
            applyResponse(ic, state, response, false);
        }
        if (bridge_->hasPendingAsyncWork(state->session_id)) {
            pending = true;
        }
        return true;
    });
    return pending;
}

class ChimeAddonFactory final : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override {
        return new ChimeAddon(manager->instance());
    }
};

FCITX_ADDON_FACTORY(ChimeAddonFactory);

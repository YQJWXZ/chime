#include "chime_bridge.hpp"
#include "chime_voice_host.hpp"
#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::cerr << "FAILED (" << __FILE__ << ":" << __LINE__ << "): " #condition << "\n";    \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

chime::EngineResponse typeAscii(chime::ChimeBridge &bridge, std::uint64_t session,
                                std::string_view text) {
    chime::EngineResponse last;
    for (const char c : text) {
        chime::KeySpec key;
        key.ascii = static_cast<std::uint8_t>(c);
        last = bridge.processKey(session, key);
    }
    return last;
}

chime::KeySpec keySpec(std::uint8_t ascii, std::uint16_t keyCode, bool shift = false) {
    chime::KeySpec key;
    key.ascii = ascii;
    key.key_code = keyCode;
    key.shift = shift;
    return key;
}

std::optional<std::size_t> findCandidate(const chime::EngineResponse &response,
                                         std::string_view text) {
    for (std::size_t i = 0; i < response.candidates.size(); ++i) {
        if (response.candidates[i].text == text) {
            return i;
        }
    }
    return std::nullopt;
}

void testJsonParser() {
    auto parsed = chime::json::parse(R"({"a":1,"b":true,"c":"nihao \u4f60\u597d","d":[1,2]})");
    CHECK(parsed.has_value());
    if (parsed) {
        CHECK(parsed->intOr("a") == 1);
        CHECK(parsed->boolOr("b"));
        CHECK(parsed->stringOr("c") == "nihao \xE4\xBD\xA0\xE5\xA5\xBD");
        const auto *array = parsed->find("d");
        CHECK(array && array->isArray() && array->array.size() == 2);
    }
    CHECK(!chime::json::parse("{bad json").has_value());
    CHECK(!chime::json::parse(R"({"a":1} trailing)").has_value());
    CHECK(!chime::json::parse(R"("unterminated)").has_value());
}

void testParseEngineResponse() {
    const std::string json =
        R"({"handled":true,"committed_text":"","preedit_text":"ni'hao","candidates":[{"text":"\u4f60\u597d","score":-1.5,"kind":"Exact","consumed_bytes":5}],"highlighted_index":1,"page_index":0,"total_pages":1,"total_candidates":1,"candidate_tones":[3],"inline_english_mode":false,"chinese_punctuation":true,"grid_expanded":false,"ghost_text":"","candidate_layout":"vertical","candidate_font_size":18,"show_status_toast":true,"replace_prev_chars":2,"toast_override":"ok","generation_id":42})";
    auto parsed = chime::parseEngineResponseJson(json);
    CHECK(parsed.has_value());
    if (parsed) {
        CHECK(parsed->valid && parsed->handled);
        CHECK(parsed->preedit_text == "ni'hao");
        CHECK(parsed->candidates.size() == 1);
        if (!parsed->candidates.empty()) {
            CHECK(parsed->candidates[0].text == "你好");
            CHECK(parsed->candidates[0].kind == "Exact");
            CHECK(parsed->candidates[0].consumed_bytes == 5);
        }
        CHECK(parsed->highlighted_index == 1);
        CHECK(parsed->candidate_layout == "vertical");
        CHECK(parsed->candidate_font_size == 18);
        CHECK(parsed->replace_prev_chars == 2);
        CHECK(parsed->toast_override == "ok");
        CHECK(parsed->generation_id == 42);
    }
    CHECK(!chime::parseEngineResponseJson("[]").has_value());
    CHECK(!chime::parseEngineResponseJson("not json").has_value());
}

void testVoiceConfigAndHostDefaults() {
    auto bridge = chime::ChimeBridge::createInMemory();
    const auto config = bridge->getVoiceConfig();
    CHECK(!config.enabled);
    CHECK(config.linux_hotkey == "right_control");
    CHECK(config.trigger_mode == "hold");
    CHECK(config.max_record_secs == 600);
    CHECK(config.output_style == "light_clean");
    CHECK(!config.auto_unload_idle);

    chime::ChimeVoiceHost host(bridge.get(), [] {});
    CHECK(!host.active());
    // Voice is disabled by default, so the hotkey is not consumed.
    CHECK(!host.handleHotkey(chime::VoicePhysicalKey::ControlRight, true));
    CHECK(!host.handleHotkey(chime::VoicePhysicalKey::ControlRight, false));
    CHECK(host.drainEvents().empty());
    host.shutdown();
    host.shutdown();
}

void testSplitSurroundingText() {
    std::string left;
    std::string right;
    chime::splitSurroundingText("你好abc", 2, &left, &right);
    CHECK(left == "你好");
    CHECK(right == "abc");

    chime::splitSurroundingText("你好", 0, &left, &right);
    CHECK(left.empty());
    CHECK(right == "你好");

    chime::splitSurroundingText("你好", 99, &left, &right);
    CHECK(left == "你好");
    CHECK(right.empty());

    chime::splitSurroundingText("a😀b", 2, &left, &right);
    CHECK(left == "a😀");
    CHECK(right == "b");
}

void testModifierTapState() {
    chime::ModifierTapState state;
    chime::ModifierEvent press;
    press.pressed = true;
    chime::ModifierEvent release;

    // Both Shift: clean left tap toggles.
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(state.process(chime::ModifierKey::ShiftLeft, release));

    // Typing while holding Shift taints the tap.
    press.uptime_seconds = 1.0;
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    state.noteNonModifierActivity();
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, release));

    // Chord with Control taints and does not toggle.
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(!state.process(chime::ModifierKey::ControlLeft, press));
    CHECK(!state.process(chime::ModifierKey::ControlLeft, release));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, release));

    // Control pressed first, then Shift, still a chord.
    CHECK(!state.process(chime::ModifierKey::ControlLeft, press));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, release));
    CHECK(!state.process(chime::ModifierKey::ControlLeft, release));

    // Next clean tap still works after the chord fully releases.
    CHECK(!state.process(chime::ModifierKey::ShiftRight, press));
    CHECK(state.process(chime::ModifierKey::ShiftRight, release));

    // Left-only Shift ignores right Shift.
    state.setRule("left_shift");
    CHECK(!state.process(chime::ModifierKey::ShiftRight, press));
    CHECK(!state.process(chime::ModifierKey::ShiftRight, release));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(state.process(chime::ModifierKey::ShiftLeft, release));

    // Control rule.
    state.setRule("both_control");
    CHECK(!state.process(chime::ModifierKey::ControlRight, press));
    CHECK(state.process(chime::ModifierKey::ControlRight, release));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, release));

    // CapsLock rule debounces bursts within 150 ms and only toggles on press.
    state.setRule("caps_lock");
    chime::ModifierEvent caps;
    caps.pressed = true;
    caps.uptime_seconds = 10.0;
    CHECK(state.process(chime::ModifierKey::CapsLock, caps));
    caps.uptime_seconds = 10.1;
    CHECK(!state.process(chime::ModifierKey::CapsLock, caps));
    caps.uptime_seconds = 10.3;
    CHECK(state.process(chime::ModifierKey::CapsLock, caps));
    CHECK(!state.process(chime::ModifierKey::CapsLock, release));

    // None disables toggling.
    state.setRule("none");
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, release));
}

void testEngineFlow() {
    auto bridge = chime::ChimeBridge::createInMemory();
    CHECK(bridge && bridge->valid());
    if (!bridge || !bridge->valid()) {
        return;
    }
    CHECK(bridge->getConfigString("english_toggle_key", "missing") == "both_shift");
    bridge->registerWakeCallback([]() {});
    CHECK(!bridge->hasPendingAsyncWork(1));

    const std::uint64_t session = bridge->createSession("test-app");
    CHECK(session != 0);
    if (session == 0) {
        return;
    }

    auto response = typeAscii(*bridge, session, "nihao");
    CHECK(response.valid);
    CHECK(response.handled);
    CHECK(!response.preedit_text.empty());
    CHECK(!response.candidates.empty());
    const auto top = findCandidate(response, "你好");
    CHECK(top.has_value());
    CHECK(findCandidate(response, "你好") == top);
    const auto punctOffFirst = bridge->togglePunctuation(session);
    CHECK(punctOffFirst.valid && !punctOffFirst.chinese_punctuation);
    const auto punctOnFirst = bridge->togglePunctuation(session);
    CHECK(punctOnFirst.valid && punctOnFirst.chinese_punctuation);

    if (top) {
        const auto selected = bridge->selectCandidate(session, *top);
        CHECK(selected.valid);
        CHECK(selected.committed_text == "你好");
        CHECK(selected.preedit_text.empty());
        CHECK(selected.candidates.empty());
    }

    // Space commits the highlighted top candidate.
    auto composing = typeAscii(*bridge, session, "nihao");
    CHECK(composing.handled && !composing.candidates.empty());
    const auto space = bridge->processKey(session, keySpec(' ', 0x31));
    CHECK(space.valid && space.handled);
    CHECK(space.committed_text == "你好");

    // Arrow/Page keys navigate candidates; Down from compact bar opens grid or moves cursor.
    auto nav = typeAscii(*bridge, session, "zhongguo");
    CHECK(nav.handled && nav.candidates.size() > 1);
    const auto beforeCursor = nav.highlighted_index;
    const auto right = bridge->processKey(session, keySpec(0, 0x7C));
    CHECK(right.valid && right.handled);
    CHECK(right.candidates.size() == nav.candidates.size());
    CHECK(right.highlighted_index != beforeCursor || nav.candidates.size() == 1);

    // Escape cancels composition.
    const auto escape = bridge->processKey(session, keySpec(0, 0x35));
    CHECK(escape.valid && escape.handled);
    CHECK(escape.preedit_text.empty());

    // Punctuation toggles between full-width and pass-through ASCII.
    const auto periodOn = bridge->processKey(session, keySpec('.', 0));
    CHECK(periodOn.valid && periodOn.handled);
    CHECK(periodOn.committed_text == "。");
    const auto punctOff = bridge->togglePunctuation(session);
    CHECK(punctOff.valid && !punctOff.chinese_punctuation);
    const auto periodOff = bridge->processKey(session, keySpec('.', 0));
    CHECK(periodOff.valid && !periodOff.handled);
    CHECK(periodOff.committed_text.empty());
    CHECK(bridge->togglePunctuation(session).chinese_punctuation);

    // Inline English toggle: letters pass through to the client.
    const auto english = bridge->toggleEnglish(session);
    CHECK(english.valid && english.inline_english_mode);
    const auto passThrough = bridge->processKey(session, keySpec('a', 0));
    CHECK(passThrough.valid && !passThrough.handled);
    CHECK(passThrough.committed_text.empty());
    const auto chinese = bridge->toggleEnglish(session);
    CHECK(chinese.valid && !chinese.inline_english_mode);
    const auto chineseAgain = bridge->processKey(session, keySpec('a', 0));
    CHECK(chineseAgain.valid && chineseAgain.handled);
    CHECK(!chineseAgain.candidates.empty());

    // Reset clears active composition.
    bridge->resetSession(session);
    const auto afterReset = bridge->processKey(session, keySpec(' ', 0x31));
    CHECK(afterReset.valid && !afterReset.handled);

    // Secure input suppresses all engine state changes.
    bridge->setSecureInput(true);
    const auto secure = bridge->processKey(session, keySpec('n', 0));
    CHECK(secure.valid && !secure.handled);
    CHECK(secure.preedit_text.empty() && secure.candidates.empty());
    bridge->setSecureInput(false);
    const auto insecure = bridge->processKey(session, keySpec('n', 0));
    CHECK(insecure.valid && insecure.handled);
    bridge->resetSession(session);

    // Surrounding-text sync is accepted without crashing.
    bridge->syncContextFromSurrounding(session, "我有", 1);
    bridge->syncContext(session, "我有", "个");
    const auto afterContext = typeAscii(*bridge, session, "n");
    CHECK(afterContext.valid && afterContext.handled);

    // Async rerank is a safe no-op when the neural backend is offline.
    CHECK(!bridge->hasPendingAsyncWork(session));
    const auto async = bridge->pollAsyncRerank(session);
    CHECK(!async.valid);

    // Multiple independent sessions.
    const std::uint64_t session2 = bridge->createSession("second-app");
    CHECK(session2 != 0 && session2 != session);
    const auto second = typeAscii(*bridge, session2, "nihao");
    CHECK(second.valid && second.handled && !second.candidates.empty());
    bridge->destroySession(session2);
    const auto afterDestroy = bridge->processKey(session2, keySpec('n', 0));
    CHECK(afterDestroy.valid && !afterDestroy.handled);

    bridge->destroySession(session);
}

} // namespace

int main() {
    testJsonParser();
    testParseEngineResponse();
    testVoiceConfigAndHostDefaults();
    testSplitSurroundingText();
    testModifierTapState();
    testEngineFlow();
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All chime bridge tests passed\n";
    return 0;
}

#include "chime_ibus_keymap.hpp"

#include <ibus.h>

#include <iostream>

namespace {

int g_failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::cerr << "FAILED (" << __FILE__ << ":" << __LINE__ << "): " #condition << "\n";    \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

void testMapAsciiAndShift() {
    chime::ibus::MappedKey mapped;
    CHECK(chime::ibus::mapKey(IBUS_KEY_a, 0, &mapped));
    CHECK(mapped.ascii == 'a' && mapped.key_code == 0);
    CHECK(chime::ibus::mapKey(IBUS_KEY_a, IBUS_SHIFT_MASK, &mapped));
    CHECK(mapped.ascii == 'A' && mapped.key_code == 0);
    CHECK(chime::ibus::mapKey(IBUS_KEY_space, 0, &mapped));
    CHECK(mapped.ascii == ' ' && mapped.key_code == 0x31);
    CHECK(chime::ibus::mapKey(IBUS_KEY_1, 0, &mapped));
    CHECK(mapped.ascii == '1' && mapped.key_code == 0);
    CHECK(chime::ibus::mapKey(IBUS_KEY_KP_7, 0, &mapped));
    CHECK(mapped.ascii == '7' && mapped.key_code == 0);
    CHECK(!chime::ibus::mapKey(0x1004f60, 0, &mapped));
}

void testSpecialKeys() {
    chime::ibus::MappedKey mapped;
    CHECK(chime::ibus::mapKey(IBUS_KEY_BackSpace, 0, &mapped));
    CHECK(mapped.ascii == 0 && mapped.key_code == 0x33);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Delete, 0, &mapped));
    CHECK(mapped.key_code == 0x33);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Return, 0, &mapped));
    CHECK(mapped.key_code == 0x24);
    CHECK(chime::ibus::mapKey(IBUS_KEY_KP_Enter, 0, &mapped));
    CHECK(mapped.key_code == 0x24);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Tab, 0, &mapped));
    CHECK(mapped.key_code == 0x30);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Escape, 0, &mapped));
    CHECK(mapped.key_code == 0x35);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Prior, 0, &mapped));
    CHECK(mapped.key_code == 0x74);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Next, 0, &mapped));
    CHECK(mapped.key_code == 0x79);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Left, 0, &mapped));
    CHECK(mapped.key_code == 0x7B);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Right, 0, &mapped));
    CHECK(mapped.key_code == 0x7C);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Down, 0, &mapped));
    CHECK(mapped.key_code == 0x7D);
    CHECK(chime::ibus::mapKey(IBUS_KEY_Up, 0, &mapped));
    CHECK(mapped.key_code == 0x7E);
    CHECK(chime::ibus::isPeriodKey(IBUS_KEY_period));
    CHECK(!chime::ibus::isPeriodKey(IBUS_KEY_comma));
}

void testModifiers() {
    CHECK(chime::ibus::modifierKey(IBUS_KEY_Shift_L) == chime::ModifierKey::ShiftLeft);
    CHECK(chime::ibus::modifierKey(IBUS_KEY_Shift_R) == chime::ModifierKey::ShiftRight);
    CHECK(chime::ibus::modifierKey(IBUS_KEY_Control_L) == chime::ModifierKey::ControlLeft);
    CHECK(chime::ibus::modifierKey(IBUS_KEY_Control_R) == chime::ModifierKey::ControlRight);
    CHECK(chime::ibus::modifierKey(IBUS_KEY_Caps_Lock) == chime::ModifierKey::CapsLock);
    CHECK(!chime::ibus::modifierKey(IBUS_KEY_a).has_value());

    chime::ModifierTapState state;
    chime::ModifierEvent press;
    press.pressed = true;
    chime::ModifierEvent release;
    CHECK(!state.process(chime::ModifierKey::ShiftLeft, press));
    CHECK(state.process(chime::ModifierKey::ShiftLeft, release));
}

} // namespace

int main() {
    testMapAsciiAndShift();
    testSpecialKeys();
    testModifiers();
    if (g_failures != 0) {
        std::cerr << g_failures << " IBus bridge test(s) failed\n";
        return 1;
    }
    std::cout << "All IBus bridge tests passed\n";
    return 0;
}

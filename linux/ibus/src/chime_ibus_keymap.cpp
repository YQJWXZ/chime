#include "chime_ibus_keymap.hpp"

#include <ibus.h>

namespace chime::ibus {

std::uint16_t specialKeyCode(unsigned int keyval) {
    switch (keyval) {
    case IBUS_KEY_BackSpace:
    case IBUS_KEY_Delete:
        return 0x33;
    case IBUS_KEY_Return:
    case IBUS_KEY_KP_Enter:
        return 0x24;
    case IBUS_KEY_Tab:
        return 0x30;
    case IBUS_KEY_Escape:
        return 0x35;
    case IBUS_KEY_Prior:
        return 0x74;
    case IBUS_KEY_Next:
        return 0x79;
    case IBUS_KEY_Left:
        return 0x7B;
    case IBUS_KEY_Right:
        return 0x7C;
    case IBUS_KEY_Down:
        return 0x7D;
    case IBUS_KEY_Up:
        return 0x7E;
    default:
        return 0;
    }
}

std::optional<ModifierKey> modifierKey(unsigned int keyval) {
    switch (keyval) {
    case IBUS_KEY_Shift_L:
        return ModifierKey::ShiftLeft;
    case IBUS_KEY_Shift_R:
        return ModifierKey::ShiftRight;
    case IBUS_KEY_Control_L:
        return ModifierKey::ControlLeft;
    case IBUS_KEY_Control_R:
        return ModifierKey::ControlRight;
    case IBUS_KEY_Caps_Lock:
        return ModifierKey::CapsLock;
    default:
        return std::nullopt;
    }
}

bool isPeriodKey(unsigned int keyval) {
    return keyval == IBUS_KEY_period;
}

bool mapKey(unsigned int keyval, unsigned int state, MappedKey *out) {
    if (out == nullptr) {
        return false;
    }

    if (keyval == IBUS_KEY_space) {
        out->ascii = ' ';
        out->key_code = 0x31;
        return true;
    }

    const std::uint16_t code = specialKeyCode(keyval);
    if (code != 0) {
        out->ascii = 0;
        out->key_code = code;
        return true;
    }

    std::uint32_t codepoint = keyval;
    if (keyval >= IBUS_KEY_KP_0 && keyval <= IBUS_KEY_KP_9) {
        codepoint = static_cast<std::uint32_t>('0' + (keyval - IBUS_KEY_KP_0));
    }
    if (codepoint >= 0x20 && codepoint <= 0x7E) {
        auto ascii = static_cast<std::uint8_t>(codepoint);
        // Match macOS `characters` bytes: Shift + letter yields the uppercase ASCII byte.
        if ((state & IBUS_SHIFT_MASK) != 0U && ascii >= 'a' && ascii <= 'z') {
            ascii = static_cast<std::uint8_t>(ascii - 32);
        }
        out->ascii = ascii;
        out->key_code = 0;
        return true;
    }
    return false;
}

} // namespace chime::ibus

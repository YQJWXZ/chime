#pragma once

#include "chime_bridge.hpp"

#include <cstdint>
#include <optional>

namespace chime::ibus {

/// Platform-neutral key event handed to `ChimeBridge::processKey`.
struct MappedKey {
    std::uint8_t ascii = 0;
    std::uint16_t key_code = 0;
};

/// Maps an IBus keysym to the macOS virtual key codes consumed by `chime_core`.
std::uint16_t specialKeyCode(unsigned int keyval);

/// Classifies an IBus modifier keysym for the shared tap state machine.
std::optional<ModifierKey> modifierKey(unsigned int keyval);

/// Returns true when the keysym is the period key (`Ctrl + .` punctuation toggle).
bool isPeriodKey(unsigned int keyval);

/// Maps an IBus key event (`keyval` + modifier `state`) to Chime's key representation.
/// Returns false for keys Chime should not consume.
bool mapKey(unsigned int keyval, unsigned int state, MappedKey *out);

} // namespace chime::ibus

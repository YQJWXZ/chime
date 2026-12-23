#pragma once

#include <glib-object.h>

/// Registers the IBus engine GType backed by the Chime C ABI.
GType chime_ibus_engine_get_type(void);

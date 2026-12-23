#include "chime_ibus_engine.hpp"

#include <ibus.h>

#include <clocale>
#include <cstdio>

namespace {

void onDisconnected(IBusBus * /*bus*/, gpointer /*user_data*/) {
    ibus_quit();
}

} // namespace

int main(int /*argc*/, char ** /*argv*/) {
    std::setlocale(LC_ALL, "");
    ibus_init();

    IBusBus *bus = ibus_bus_new();
    if (bus == nullptr || !ibus_bus_is_connected(bus)) {
        std::fprintf(stderr, "chime-ibus-engine: ibus-daemon does not exist\n");
        if (bus != nullptr) {
            g_object_unref(bus);
        }
        return 1;
    }
    g_signal_connect(bus, "disconnected", G_CALLBACK(onDisconnected), nullptr);

    IBusFactory *factory = ibus_factory_new(ibus_bus_get_connection(bus));
    ibus_factory_add_engine(factory, "chime", chime_ibus_engine_get_type());

    const guint32 result = ibus_bus_request_name(
        bus, "org.freedesktop.IBus.Chime",
        IBUS_BUS_NAME_FLAG_ALLOW_REPLACEMENT | IBUS_BUS_NAME_FLAG_REPLACE_EXISTING);
    if (result == 0U) {
        std::fprintf(stderr, "chime-ibus-engine: failed to request org.freedesktop.IBus.Chime\n");
        g_object_unref(factory);
        g_object_unref(bus);
        return 1;
    }

    ibus_main();
    g_object_unref(factory);
    g_object_unref(bus);
    return 0;
}

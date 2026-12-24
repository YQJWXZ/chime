#!/usr/bin/env bash
# Runs the headless IBus end-to-end test in an isolated session.
#
# Usage:
#   dbus-run-session -- linux/ibus/tests/run_ibus_e2e.sh
#
# Requires dbus-run-session, python3-gi (with IBus GIR typelib), a built
# linux/ibus/build/chime-ibus-engine, and either a system ibus-daemon or an extracted
# IBus installation passed via IBUS_ROOT (expects <root>/usr/bin/ibus-daemon).
# Set CHIME_E2E_RESOURCES_DIR to a directory containing core.imedict (default: <repo>/dist).
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../../.." && pwd)"
resources_dir="${CHIME_E2E_RESOURCES_DIR:-$repo/dist}"
engine_bin="${CHIME_IBUS_ENGINE:-$repo/linux/ibus/build/chime-ibus-engine}"
component_template="$repo/linux/ibus/data/chime.xml.in"

if [ ! -f "$resources_dir/core.imedict" ]; then
    echo "ERROR: $resources_dir/core.imedict is missing." >&2
    echo "       Run 'make linux-core-dict' (downloads the official release dictionary)" >&2
    echo "       or 'make build-core-dict', or set CHIME_E2E_RESOURCES_DIR." >&2
    exit 2
fi
if [ ! -x "$engine_bin" ]; then
    echo "ERROR: $engine_bin is missing; run 'make ibus-build' first." >&2
    exit 2
fi
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
    echo "ERROR: run this script under 'dbus-run-session -- ...' for an isolated session bus." >&2
    exit 2
fi
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import gi' >/dev/null 2>&1; then
    echo "ERROR: python3-gi (PyGObject) is required." >&2
    exit 2
fi

if [ -n "${IBUS_ROOT:-}" ]; then
    ibus_daemon="$IBUS_ROOT/usr/bin/ibus-daemon"
    export LD_LIBRARY_PATH="$IBUS_ROOT/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export GI_TYPELIB_PATH="$IBUS_ROOT/usr/lib/girepository-1.0${GI_TYPELIB_PATH:+:$GI_TYPELIB_PATH}"
    if [ -d "$IBUS_ROOT/usr/share/locale" ]; then
        export XDG_DATA_DIRS="$IBUS_ROOT/usr/share${XDG_DATA_DIRS:+:$XDG_DATA_DIRS}"
    fi
else
    ibus_daemon="$(command -v ibus-daemon || true)"
fi
if [ -z "$ibus_daemon" ] || [ ! -x "$ibus_daemon" ]; then
    echo "ERROR: ibus-daemon is not installed (install ibus, or set IBUS_ROOT)." >&2
    exit 2
fi

if ! python3 -c 'import gi; gi.require_version("IBus", "1.0")' >/dev/null 2>&1; then
    echo "ERROR: IBus GIR typelib is required (install ibus / gir1.2-ibus-1.0, or set IBUS_ROOT)." >&2
    exit 2
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/chime-ibus-e2e.XXXXXX")"
log="$tmp/ibus.log"
mkdir -p "$tmp/component" "$tmp/home" "$tmp/xdg-config/chime" "$tmp/xdg-data" \
    "$tmp/xdg-cache" "$tmp/run" "$tmp/models/voice" "$tmp/models/rewrite"
chmod 700 "$tmp/run"
cat > "$tmp/xdg-config/chime/config.toml" <<'EOF'
[voice]
enabled = true
linux_hotkey = "right_control"
max_record_secs = 30
auto_unload_idle = false
EOF
printf '{}\n' > "$tmp/models/voice/voice_config.json"
: > "$tmp/models/voice/model.safetensors"
: > "$tmp/models/voice/vocab.json"
: > "$tmp/models/voice/merges.txt"
printf '{}\n' > "$tmp/models/rewrite/config.json"
: > "$tmp/models/rewrite/model.safetensors"
: > "$tmp/primary.txt"
export CHIME_E2E_PRIMARY_FILE="$tmp/primary.txt"
export CHIME_AUDIO_CAPTURE_CMD="python3 $repo/linux/common/tests/fake_audio_capture.py"
export CHIME_VOICE_WORKER="$repo/linux/common/tests/fake_voice_worker.py"
export CHIME_REWRITE_WORKER="$repo/linux/common/tests/fake_rewrite_worker.py"
export CHIME_VOICE_MODEL_DIR="$tmp/models/voice"
export CHIME_REWRITE_MODEL_DIR="$tmp/models/rewrite"
export CHIME_PRIMARY_SELECTION_CMD='if [ -s "$CHIME_E2E_PRIMARY_FILE" ]; then cat "$CHIME_E2E_PRIMARY_FILE"; fi'

cleanup() {
    if [ -n "${ibus_pid:-}" ] && kill -0 "$ibus_pid" 2>/dev/null; then
        kill "$ibus_pid" 2>/dev/null || true
        wait "$ibus_pid" 2>/dev/null || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT

sed "s|@CHIME_IBUS_ENGINE_PATH@|$engine_bin|" "$component_template" > "$tmp/component/chime.xml"

export HOME="$tmp/home"
export XDG_CONFIG_HOME="$tmp/xdg-config"
export XDG_DATA_HOME="$tmp/xdg-data"
export XDG_CACHE_HOME="$tmp/xdg-cache"
export XDG_RUNTIME_DIR="$tmp/run"
export IBUS_COMPONENT_PATH="$tmp/component"
export CHIME_RESOURCES_DIR="$resources_dir"

"$ibus_daemon" --single --panel=disable --config=disable --emoji-extension=disable \
    --verbose >"$log" 2>&1 &
ibus_pid=$!

if ! timeout 30s python3 "$script_dir/ibus_e2e_test.py"; then
    echo "--- ibus-daemon log (tail) ---" >&2
    tail -80 "$log" >&2 || true
    exit 1
fi

if ! kill -0 "$ibus_pid" 2>/dev/null; then
    echo "ERROR: ibus-daemon exited during the test" >&2
    tail -80 "$log" >&2 || true
    exit 1
fi

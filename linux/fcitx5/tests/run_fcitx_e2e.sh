#!/usr/bin/env bash
# Runs the headless Fcitx5 end-to-end test in an isolated session.
#
# Usage:
#   dbus-run-session -- linux/fcitx5/tests/run_fcitx_e2e.sh
#
# Requires fcitx5, dbus-run-session, python3-gi, and a built linux/fcitx5/build.
# Set CHIME_E2E_RESOURCES_DIR to a directory containing core.imedict (default: <repo>/dist).
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../../.." && pwd)"
resources_dir="${CHIME_E2E_RESOURCES_DIR:-$repo/dist}"
addon_build="${CHIME_FCITX5_ADDON_DIR:-$repo/linux/fcitx5/build}"

if [ ! -f "$resources_dir/core.imedict" ]; then
    echo "ERROR: $resources_dir/core.imedict is missing." >&2
    echo "       Run 'make linux-core-dict' (downloads the official release dictionary)" >&2
    echo "       or 'make build-core-dict', or set CHIME_E2E_RESOURCES_DIR." >&2
    exit 2
fi
if [ ! -f "$addon_build/libchime-fcitx5.so" ]; then
    echo "ERROR: $addon_build/libchime-fcitx5.so is missing; run 'make fcitx5-build' first or set CHIME_FCITX5_ADDON_DIR." >&2
    exit 2
fi
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
    echo "ERROR: run this script under 'dbus-run-session -- ...' for an isolated session bus." >&2
    exit 2
fi
if ! command -v fcitx5 >/dev/null 2>&1; then
    echo "ERROR: fcitx5 is not installed (install fcitx5 and its modules)." >&2
    exit 2
fi
if ! python3 -c 'import gi' >/dev/null 2>&1; then
    echo "ERROR: python3-gi (PyGObject) is required." >&2
    exit 2
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/chime-fcitx5-e2e.XXXXXX")"
log="$tmp/fcitx5.log"
mkdir -p "$tmp/config/fcitx5" "$tmp/data/fcitx5/addon" "$tmp/data/fcitx5/inputmethod" "$tmp/home" \
    "$tmp/xdg-config/chime" "$tmp/xdg-data" "$tmp/xdg-cache" "$tmp/run" \
    "$tmp/models/voice" "$tmp/models/rewrite"
# Make the repo's addon/input-method metadata visible without a system install.
cp "$repo/linux/fcitx5/data/chime.conf" "$tmp/data/fcitx5/addon/chime.conf"
cp "$repo/linux/fcitx5/data/chime-inputmethod.conf" "$tmp/data/fcitx5/inputmethod/chime.conf"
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
    if [ -n "${fcitx_pid:-}" ] && kill -0 "$fcitx_pid" 2>/dev/null; then
        kill "$fcitx_pid" 2>/dev/null || true
        wait "$fcitx_pid" 2>/dev/null || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT

# Keep Shift free for Chime's configured modifier-tap toggle. Fcitx's default or Omarchy
# profile often binds Shift+Shift_L as a trigger key; that would switch to keyboard-us before
# Chime can toggle inline English.
cat > "$tmp/config/fcitx5/config" <<'EOF'
[Hotkey]
AltTriggerKeys=
[Hotkey/TriggerKeys]
0=Zenkaku_Hankaku
EOF

cat > "$tmp/config/fcitx5/profile" <<'EOF'
[Groups/0]
Name=Default
Default Layout=us
DefaultIM=chime

[Groups/0/Items/0]
Name=keyboard-us
Layout=

[Groups/0/Items/1]
Name=chime
Layout=

[GroupOrder]
0=Default
EOF

addon_dirs="$addon_build"
for dir in /usr/lib/fcitx5 /usr/lib/*-linux-gnu/fcitx5 /usr/local/lib/fcitx5; do
    if [ -d "$dir" ]; then
        case ":$addon_dirs:" in
            *":$dir:"*) ;;
            *) addon_dirs="$addon_dirs:$dir" ;;
        esac
    fi
done

export HOME="$tmp/home"
export XDG_CONFIG_HOME="$tmp/xdg-config"
export XDG_DATA_HOME="$tmp/xdg-data"
export XDG_CACHE_HOME="$tmp/xdg-cache"
export XDG_RUNTIME_DIR="$tmp/run"
export FCITX_CONFIG_HOME="$tmp/config/fcitx5"
export FCITX_DATA_HOME="$tmp/data"
export FCITX_ADDON_DIRS="$addon_dirs"
export CHIME_RESOURCES_DIR="$resources_dir"

fcitx5 --disable="wayland,waylandim,xcb,classicui,xim,notificationitem,kimpanel,notifications" \
    >"$log" 2>&1 &
fcitx_pid=$!

if ! python3 "$script_dir/fcitx_e2e_test.py" --wait-fcitx --log "$log"; then
    echo "--- fcitx5 log (tail) ---" >&2
    tail -80 "$log" >&2 || true
    exit 1
fi

if ! kill -0 "$fcitx_pid" 2>/dev/null; then
    echo "ERROR: fcitx5 exited during the test" >&2
    tail -80 "$log" >&2 || true
    exit 1
fi

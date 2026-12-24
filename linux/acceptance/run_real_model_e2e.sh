#!/usr/bin/env bash
# Runs real-model headless acceptance for one Linux frontend in an isolated session.
#
# Usage:
#   dbus-run-session -- linux/acceptance/run_real_model_e2e.sh fcitx5
#   dbus-run-session -- linux/acceptance/run_real_model_e2e.sh ibus
#
# Required environment (paths can be overridden if your model install differs):
#   CHIME_REAL_VOICE_DIR   (default ~/.local/share/chime/models/voice)
#   CHIME_REAL_REWRITE_DIR (default ~/.local/share/chime/models/rewrite)
#   CHIME_REAL_NEURAL_DIR  (default ~/.local/share/chime/neural)
#   CHIME_REAL_DICTATE_PCM (16 kHz mono S16LE speech PCM, ~2 s)
#   CHIME_REAL_REWRITE_PCM (16 kHz mono S16LE speech PCM, ~2 s)
#   IBUS_ROOT              (optional extracted IBus root; required if ibus-daemon is not installed)
set -euo pipefail

frontend="${1:-fcitx5}"
if [ "$frontend" != "fcitx5" ] && [ "$frontend" != "ibus" ]; then
    echo "usage: $0 {fcitx5|ibus}" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
resources_dir="${CHIME_E2E_RESOURCES_DIR:-$repo/dist}"
addon_build="${CHIME_FCITX5_ADDON_DIR:-$repo/linux/fcitx5/build}"
ibus_engine="${CHIME_IBUS_ENGINE:-$repo/linux/ibus/build/chime-ibus-engine}"
voice_worker="${CHIME_VOICE_WORKER:-$repo/target/release/chime-voice-worker}"
rewrite_worker="${CHIME_REWRITE_WORKER:-$repo/target/release/chime-rewrite-worker}"
voice_model="${CHIME_REAL_VOICE_DIR:-$HOME/.local/share/chime/models/voice}"
rewrite_model="${CHIME_REAL_REWRITE_DIR:-$HOME/.local/share/chime/models/rewrite}"
neural_model="${CHIME_REAL_NEURAL_DIR:-$HOME/.local/share/chime/neural}"
dictate_pcm="${CHIME_REAL_DICTATE_PCM:-}"
rewrite_pcm="${CHIME_REAL_REWRITE_PCM:-}"

for f in "$resources_dir/core.imedict" "$voice_worker" "$rewrite_worker" \
    "$voice_model/voice_config.json" "$rewrite_model/config.json" "$neural_model/config.json"; do
    if [ ! -e "$f" ]; then echo "ERROR: missing $f" >&2; exit 2; fi
done
for f in "$dictate_pcm" "$rewrite_pcm"; do
    if [ -z "$f" ] || [ ! -s "$f" ]; then echo "ERROR: set CHIME_REAL_DICTATE_PCM and CHIME_REAL_REWRITE_PCM" >&2; exit 2; fi
done
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]; then
    echo "ERROR: run under 'dbus-run-session -- ...'" >&2
    exit 2
fi
if ! python3 -c 'import gi' >/dev/null 2>&1; then
    echo "ERROR: python3-gi is required" >&2
    exit 2
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/chime-real-e2e.XXXXXX")"
log="$tmp/$frontend.log"
mkdir -p "$tmp/home" "$tmp/xdg-config/chime" "$tmp/xdg-data/chime" "$tmp/xdg-cache" "$tmp/run" "$tmp/component" "$tmp/fcitx-config/fcitx5"
chmod 700 "$tmp/run"
ln -s "$neural_model" "$tmp/xdg-data/chime/neural"
cp "$dictate_pcm" "$tmp/audio.pcm"
: > "$tmp/primary.txt"

cat > "$tmp/xdg-config/chime/config.toml" <<'EOF'
cpu_rerank_enabled = true
[voice]
enabled = true
linux_hotkey = "right_control"
max_record_secs = 30
output_style = "light_clean"
auto_unload_idle = false
EOF

export CHIME_REPO_ROOT="$repo"
export CHIME_E2E_PRIMARY_FILE="$tmp/primary.txt"
export CHIME_REAL_AUDIO_FILE="$tmp/audio.pcm"
export CHIME_REAL_DICTATE_PCM="$dictate_pcm"
export CHIME_REAL_REWRITE_PCM="$rewrite_pcm"
export CHIME_AUDIO_CAPTURE_CMD="python3 $repo/linux/acceptance/replay_audio_capture.py $tmp/audio.pcm"
export CHIME_VOICE_WORKER="$voice_worker"
export CHIME_REWRITE_WORKER="$rewrite_worker"
export CHIME_VOICE_MODEL_DIR="$voice_model"
export CHIME_REWRITE_MODEL_DIR="$rewrite_model"
export CHIME_PRIMARY_SELECTION_CMD='if [ -s "$CHIME_E2E_PRIMARY_FILE" ]; then cat "$CHIME_E2E_PRIMARY_FILE"; fi'
export CHIME_RESOURCES_DIR="$resources_dir"
export HOME="$tmp/home"
export XDG_CONFIG_HOME="$tmp/xdg-config"
export XDG_DATA_HOME="$tmp/xdg-data"
export XDG_CACHE_HOME="$tmp/xdg-cache"
export XDG_RUNTIME_DIR="$tmp/run"

cleanup() {
    if [ -n "${daemon_pid:-}" ] && kill -0 "$daemon_pid" 2>/dev/null; then
        kill "$daemon_pid" 2>/dev/null || true
        wait "$daemon_pid" 2>/dev/null || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT

if [ "$frontend" = "fcitx5" ]; then
    if [ ! -f "$addon_build/libchime-fcitx5.so" ]; then
        echo "ERROR: $addon_build/libchime-fcitx5.so is missing; run 'make fcitx5-build' first or set CHIME_FCITX5_ADDON_DIR" >&2; exit 2
    fi
    cat > "$tmp/fcitx-config/fcitx5/config" <<'EOF'
[Hotkey]
AltTriggerKeys=
[Hotkey/TriggerKeys]
0=Zenkaku_Hankaku
EOF
    cat > "$tmp/fcitx-config/fcitx5/profile" <<'EOF'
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
            case ":$addon_dirs:" in *":$dir:"*) ;; *) addon_dirs="$addon_dirs:$dir" ;; esac
        fi
    done
    export FCITX_CONFIG_HOME="$tmp/fcitx-config/fcitx5"
    export FCITX_DATA_HOME="$tmp/xdg-data/fcitx"
    export FCITX_ADDON_DIRS="$addon_dirs"
    fcitx5 --disable="wayland,waylandim,xcb,classicui,xim,notificationitem,kimpanel,notifications" >"$log" 2>&1 &
    daemon_pid=$!
    if ! timeout 600s python3 "$repo/linux/acceptance/real_model_e2e_test.py" --frontend fcitx5; then
        echo "--- fcitx5 log (tail) ---" >&2; tail -100 "$log" >&2 || true; exit 1
    fi
else
    if [ ! -x "$ibus_engine" ]; then echo "ERROR: run 'make ibus-build' first" >&2; exit 2; fi
    if [ -n "${IBUS_ROOT:-}" ]; then
        ibus_daemon="$IBUS_ROOT/usr/bin/ibus-daemon"
        export LD_LIBRARY_PATH="$IBUS_ROOT/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export GI_TYPELIB_PATH="$IBUS_ROOT/usr/lib/girepository-1.0${GI_TYPELIB_PATH:+:$GI_TYPELIB_PATH}"
        [ -d "$IBUS_ROOT/usr/share/locale" ] && export XDG_DATA_DIRS="$IBUS_ROOT/usr/share${XDG_DATA_DIRS:+:$XDG_DATA_DIRS}"
    else
        ibus_daemon="$(command -v ibus-daemon || true)"
    fi
    if [ -z "$ibus_daemon" ] || [ ! -x "$ibus_daemon" ]; then echo "ERROR: ibus-daemon not found" >&2; exit 2; fi
    if ! python3 -c 'import gi; gi.require_version("IBus", "1.0")' >/dev/null 2>&1; then
        echo "ERROR: IBus GIR typelib is required" >&2; exit 2
    fi
    sed "s|@CHIME_IBUS_ENGINE_PATH@|$ibus_engine|" "$repo/linux/ibus/data/chime.xml.in" > "$tmp/component/chime.xml"
    export IBUS_COMPONENT_PATH="$tmp/component"
    "$ibus_daemon" --single --panel=disable --config=disable --emoji-extension=disable --verbose >"$log" 2>&1 &
    daemon_pid=$!
    if ! timeout 600s python3 "$repo/linux/acceptance/real_model_e2e_test.py" --frontend ibus; then
        echo "--- ibus log (tail) ---" >&2; tail -100 "$log" >&2 || true; exit 1
    fi
fi
if ! kill -0 "$daemon_pid" 2>/dev/null; then
    echo "ERROR: $frontend exited during acceptance" >&2; tail -100 "$log" >&2 || true; exit 1
fi

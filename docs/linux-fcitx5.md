# Chime on Linux (Fcitx5)

This guide covers the experimental Linux host for Chime: a native **Fcitx5** input-method addon
(`linux/fcitx5/`) that talks to the portable Rust engine through the `chime-ffi` C ABI.

The Linux milestone ships **keyboard Pinyin only** (Stage-1 lattice/lexicon decoding + local user
history). Apple Silicon features such as MLX neural reranking, voice dictation, and rewrite are not
available on Linux yet. See [Known limitations](#known-limitations).

## What is included

| Component | Path | Purpose |
| --- | --- | --- |
| Fcitx5 addon | `linux/fcitx5/src/chime_addon.{hpp,cpp}` | Engine/session lifecycle, key mapping, preedit + candidate UI, context sync |
| Thin bridge | `linux/fcitx5/src/chime_bridge.{hpp,cpp}` | Fcitx-independent wrapper over `chime-ffi` plus JSON decoding and modifier-tap state machine |
| JSON parser | `linux/fcitx5/src/json.{hpp,cpp}` | Dependency-free `EngineResponse` parser |
| Tests | `linux/fcitx5/tests/chime_bridge_test.cpp` | Headless bridge/state-machine tests (`ctest`) |
| Addon metadata | `linux/fcitx5/data/chime.conf`, `chime-inputmethod.conf` | Fcitx5 addon + `Chime 拼音` input-method registration |

The addon loads the engine with `chime_engine_new_default`, so on Linux Chime stores its data in
standard XDG locations:

- Config: `${XDG_CONFIG_HOME:-~/.config}/chime/config.toml`
- Data: `${XDG_DATA_HOME:-~/.local/share}/chime/` (`user_store.db`, optional `dicts/`, `packs/`)
- Cache: `${XDG_CACHE_HOME:-~/.cache}/chime/`
- Runtime: `${XDG_RUNTIME_DIR:-/run/user/$UID}/chime/`

## Build and install

Requirements:

- Rust toolchain matching `rust-toolchain.toml` (install via [rustup](https://rustup.rs/) if your
  distro's `cargo` is older)
- CMake >= 3.20, a C++20 compiler, `pkg-config`
- Fcitx5 5.1.25 development headers/libraries (`Fcitx5Core`, `Fcitx5Config`, `Fcitx5Utils`)

The build links the `chime-ffi` **static** library built with `--no-default-features` (the Apple
MLX/voice/rewrite code is compiled out on Linux).

### Arch Linux

```bash
sudo pacman -S --needed base-devel cmake pkgconf fcitx5 fcitx5-chinese-addons \
  fcitx5-gtk fcitx5-qt fcitx5-configtool rust
# If the distro Rust is older than rust-toolchain.toml, install rustup and use `rustup toolchain install`

# From the repository root:
make fcitx5-test          # builds libchime_ffi.a, addon, and runs headless bridge tests
sudo make fcitx5-install  # installs prebuilt files (no build/rustup under sudo):
                          #   /usr/lib/fcitx5/libchime-fcitx5.so
                          #   /usr/share/fcitx5/addon/chime.conf
                          #   /usr/share/fcitx5/inputmethod/chime.conf
```

> Never run `make fcitx5-build` or `make fcitx5-test` under `sudo`: root's `$HOME` points to
> `/root`, so `rustup` may install the toolchain pinned in `rust-toolchain.toml` again and `cargo`
> will use a separate cache, recompiling the workspace. Build as your normal user, then run
> `sudo make fcitx5-install` (or `sudo cmake --install linux/fcitx5/build`). If a previous `sudo`
> build left root-owned files, fix them with:
> `sudo chown -R "$USER:$USER" target linux/fcitx5/build`.

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config \
  fcitx5 fcitx5-chinese-addons fcitx5-frontend-gtk3 fcitx5-frontend-gtk4 \
  fcitx5-frontend-qt5 fcitx5-configtool \
  libfcitx5core-dev libfcitx5config-dev libfcitx5utils-dev
# Install Rust with rustup (matching rust-toolchain.toml)

make fcitx5-test
sudo make fcitx5-install
```

CMake resolves the distro's Fcitx5 install directories automatically (for example
`/usr/lib/x86_64-linux-gnu/fcitx5` on multiarch Ubuntu). The Make targets install with
`CMAKE_INSTALL_PREFIX=/usr`; override with `make fcitx5-install FCITX5_PREFIX=/usr/local`.
To install into a custom prefix instead:

```bash
cmake -S linux/fcitx5 -B linux/fcitx5/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build linux/fcitx5/build --parallel
cmake --install linux/fcitx5/build
# Ensure Fcitx5 searches that addon/data directory for your setup.
```

Useful Make targets:

```bash
make fcitx5-build   # configure + build addon and tests
make fcitx5-test    # build + run ctest
make fcitx5-install # install prebuilt files (run fcitx5-build first; safe under sudo)
make fcitx5-clean   # remove linux/fcitx5/build
```

## Chinese dictionary (`core.imedict`)

The engine needs the compiled full lexicon `core.imedict`. Without it the addon falls back to the
tiny built-in unit-test seed (`crates/lexicon/data/unit_test_seed.yaml`, only a few dozen words), so
most pinyin inputs produce unrelated single-character candidates.

Build it locally:

```bash
make build-core-dict      # produces dist/core.imedict (uses uv + model/data tooling)
```

Or extract `core.imedict` from the official release app zip (the file is platform-independent):

```bash
mkdir -p dist
curl -L --retry 5 -o /tmp/chime-app.zip \
  "https://github.com/tyrchen/chime/releases/download/v$(cargo metadata --format-version 1 --no-deps | jq -r '.packages[0].version')/Chime-app-v$(cargo metadata --format-version 1 --no-deps | jq -r '.packages[0].version')-macos-arm64.zip"
unzip -p /tmp/chime-app.zip Chime.app/Contents/Resources/core.imedict > dist/core.imedict
```

Then rebuild and reinstall; CMake installs `dist/core.imedict` (when present) to
`<prefix>/share/chime/core.imedict`:

```bash
make fcitx5-build
sudo make fcitx5-install
systemctl --user restart omarchy-fcitx5.service   # or exit and restart fcitx5
```

> `fcitx5-remote -r` only reloads configuration; it does **not** unload/reload an updated
> `libchime-fcitx5.so`. Restart the Fcitx5 process (or log out/in) after rebuilding/installing
> the addon.

The addon searches for `core.imedict` in this order: `$CHIME_RESOURCES_DIR`,
`<CMAKE_INSTALL_PREFIX>/share/chime`, then `$XDG_DATA_HOME/chime` (default
`~/.local/share/chime`). Check the Fcitx5 log:

- `Chime: using resources dir /usr/share/chime` — dictionary loaded.
- `Chime: core.imedict not found ... using tiny built-in test lexicon` — install the dictionary
  and restart Fcitx5.

## Enable and configure Fcitx5

1. Make sure Fcitx5 is your active input method framework. Environment variables (put them in
   `~/.config/environment.d/90-fcitx5.conf` or your compositor/session config):

   ```ini
   XMODIFIERS=@im=fcitx
   GTK_IM_MODULE=fcitx
   QT_IM_MODULE=fcitx
   SDL_IM_MODULE=fcitx
   ```

   On Wayland compositors, start Fcitx5 with the session (for example
   `exec-once = fcitx5 -d` in Hyprland, or your compositor's autostart). Log out and back in, or
   export the variables in the current shell for testing.

2. Restart the Fcitx5 process so it discovers the newly installed addon:

   ```bash
   systemctl --user restart omarchy-fcitx5.service   # Omarchy
   # Generic: fcitx5-remote -e && fcitx5 -d
   ```

3. Open `fcitx5-configtool`, switch to the **Input Method** tab, search for **Chime 拼音**, and add
   it to your group. Keep `keyboard-us` (or your layout) as the first item and `Chime 拼音` after
   it, or bind a trigger key to switch.

   You can verify discovery from the command line:

   ```bash
   grep -R "Chime" /usr/share/fcitx5/addon/chime.conf /usr/share/fcitx5/inputmethod/chime.conf
   fcitx5-diagnose
   ```

4. Select Chime and type `nihao` — the preedit should show `ni'hao`, and Fcitx5's candidate panel
   should list `你好`.

## Using Chime

| Action | Keys / behavior |
| --- | --- |
| Type Pinyin | `nihao`, `zhongguo`, `wo'men`, abbreviations like `zgr` |
| Choose candidate | `Space` or `1`–`9`; click a candidate in Fcitx5's panel |
| Move candidate highlight | `Left` / `Right` / `Up` / `Down`; `Tab` cycles |
| Page candidates | `PageUp` / `PageDown` (and configured Chime paging keys such as `-`/`=`, `[`/`]`, `,`/`.`) |
| Commit raw input | `Enter` while composing |
| Cancel composition | `Escape` |
| Delete / edit | `Backspace` |
| Toggle English mode | Clean tap of **Left or Right Shift** (default `both_shift`); in English mode keys pass through to the app |
| Toggle punctuation | `Ctrl + .` switches full-width Chinese punctuation on/off |
| Ghost completion | Not accepted on Linux yet: hidden idle `Tab` suggestions are suppressed so `Tab` always reaches the application (no ghost preview is drawn yet) |

Configuration lives in `~/.config/chime/config.toml` and is shared with the engine (scheme, fuzzy
Pinyin, Pangu spacing, candidate layout, paging shortcuts, `english_toggle_key`, etc.). The addon
watches the file's modification time and hot-reloads `config.toml` (including
`english_toggle_key`) on the next key press or input-method activation; no Fcitx restart is needed.
On Linux there is no Fcitx settings panel for these options yet.

## Known limitations

- **No neural rerank / voice / rewrite**: the Linux build uses `chime-ffi --no-default-features`.
  The async rerank wake callback is wired to `chime_poll_async_rerank`, which is a safe no-op
  (`null`) when the Apple backend is absent. Voice dictation and rewrite are not exposed.
- **No custom Chime candidate window**: Fcitx5's own UI renders preedit and candidates. The 5×5
  grid toggle is approximated with Fcitx's paging: an expanded grid returns up to 25 candidates
  shown as five 5-candidate pages (one row per page, labels `1`–`5`); clicking maps to the exact
  grid cell. It is not a simultaneous 5×5 window, and Chime's macOS themes/font presets do not
  apply; candidates use Fcitx5's active theme.
- **Ghost completion has no preview**: hidden idle `Tab` ghost commits are suppressed on Linux so
  `Tab` always reaches the application; ghost suggestions will return once a preview UI exists.
- **`replace_prev_chars` fallback is best-effort**: inline English auto-correct/undo uses
  `InputContext::deleteSurroundingText` when the client advertises SurroundingText; otherwise it
  synthesizes Backspace key events via `InputContext::forwardKey`. Clients that ignore forwarded
  keys may still fail to replace the previous word.
- **Surrounding context is best-effort**: synced through Fcitx5 when the client reports valid
  surrounding text; otherwise Chime tracks its own committed text.
- **Config UI**: edit `~/.config/chime/config.toml` manually; there is no Chime settings window on
  Linux.

## Smoke-test checklist

Run the automated headless suite first:

```bash
make fcitx5-test
# expected: "All chime bridge tests passed"
```

Then verify manually in a real desktop session (X11 and Wayland):

| Area | Steps | Expected |
| --- | --- | --- |
| Load | Restart Fcitx5, open `fcitx5-configtool` | **Chime 拼音** is listed; logs show `Loaded addon chime` |
| Typing | Type `nihao` in a text editor/browser | Preedit `ni'hao`, candidate `你好` |
| Commit | Press `Space` (and separately `1`) | `你好` is inserted; preedit clears |
| Candidate selection | Type `zhongguo`, click candidate 2 in panel | Clicked candidate commits; composition clears |
| Paging | Type a long input, press `PageDown` / `PageUp` or arrows | Highlight/page moves through candidates, then commits correctly |
| Raw commit / cancel | Compose and press `Enter`; compose and press `Escape` | `Enter` commits raw letters; `Escape` cancels composition |
| English toggle | Tap Left Shift once, type `hello`, tap Left Shift again | First tap shows `En`/English status and `hello` goes directly to app; second returns to Chinese |
| English auto-correct | In a non-terminal app, tap Shift to enter `英`, type `Teh` then `Space`; press `Backspace` once | `Teh ` becomes `The ` (toast `Teh → The`); immediate Backspace restores `Teh` (terminals are excluded by design) |
| Punctuation | In Chinese mode press `.`; press `Ctrl + .`; press `.` again | First commits `。`; after toggle, `.` commits ASCII `.` |
| Password field | Focus a password field (e.g. login prompt) | No candidates/preedit; keystrokes reach the field unchanged |
| Context sync | Type `我有` then `100` with Pangu spacing enabled | Spacing behavior matches `chime_core` / macOS (when client provides surrounding text) |
| Multi-app | Switch between two apps while composing | Composition state stays per input context; no stale preedit in the other app |
| X11 + Wayland | Repeat typing/commit/English/punctuation in both session types | Works in both; Fcitx5 frontends installed for GTK/Qt apps |

### Troubleshooting

- **Chime not listed after install / old behavior after updating**: confirm the library and
  config files exist under `${FCITX_INSTALL_ADDONDIR}` and `${FCITX_INSTALL_PKGDATADIR` (inspect
  `linux/fcitx5/build/install_manifest.txt`), restart the Fcitx5 **process**
  (`systemctl --user restart omarchy-fcitx5.service` on Omarchy), then check `fcitx5-diagnose`
  and Fcitx5 logs. `fcitx5-remote -r` only reloads config, not the addon library.
- **`ldd /usr/lib/fcitx5/libchime-fcitx5.so` shows missing libraries**: install Fcitx5 dev/runtime
  packages for your distro and rebuild.
- **Shift tap does not toggle**: another Fcitx5 hotkey/temporary-English rule may be consuming
  Shift, or `english_toggle_key` in `config.toml` is set to `none`/another modifier. The setting
  is hot-reloaded on the next key press.
- **Expanded grid shows only five candidates per page**: expected; Fcitx5's classic candidate UI
  cannot draw a simultaneous 5×5 grid, so Chime pages one 5-candidate row at a time with labels
  `1`–`5`.

## Troubleshooting builds

- `cmake` cannot find `Fcitx5Core`: install the Fcitx5 development package for your distro.
- `cargo` reports a toolchain mismatch: run `rustup toolchain install` from the repository root or
  `rustup override set` as needed.
- If Cargo target artifacts live somewhere else, pass
  `-DCHIME_FFI_TARGET_DIR=/path/to/target` to CMake (the Makefile passes the workspace Cargo target
  directory automatically).

## Status and next steps

Phase 3 of `docs/adr/0001-linux-port-and-compute-backend.md` delivers the Fcitx5 host, bridge
tests, build targets, and this guide. IBus support, a non-Metal CPU compute backend for neural
reranking, and Linux packaging/CI are follow-up phases.

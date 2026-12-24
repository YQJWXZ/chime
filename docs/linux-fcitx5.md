# Chime on Linux (Fcitx5)

This guide covers the experimental Linux host for Chime: a native **Fcitx5** input-method addon
(`linux/fcitx5/`) that talks to the portable Rust engine through the `chime-ffi` C ABI.

The Linux milestone ships **keyboard Pinyin** (Stage-1 lattice/lexicon decoding + local user
history), an optional pure-Rust **CPU neural reranker** when a compatible text-model bundle is
installed, the portable **CPU rewrite model + worker** (`chime-rewrite`), and a portable **CPU
Qwen3-ASR engine** (`chime-compute-cpu` + `chime-voice`). The Fcitx5 addon now integrates
**hold-to-talk voice dictation** and **selected-text voice rewrite** through the shared Linux
voice host (`linux/common/src/chime_voice_host.{hpp,cpp}`), spawning the bundled
`chime-voice-worker` / `chime-rewrite-worker` binaries. Model packs are not downloaded
automatically; an optional GTK4 settings window is described in
[`linux-settings.md`](linux-settings.md); see
[Voice dictation and selected-text rewrite](#voice-dictation-and-selected-text-rewrite) and
[Known limitations](#known-limitations).

## What is included

| Component | Path | Purpose |
| --- | --- | --- |
| Fcitx5 addon | `linux/fcitx5/src/chime_addon.{hpp,cpp}` | Engine/session lifecycle, key mapping, preedit + candidate UI, context sync |
| Shared bridge | `linux/common/src/chime_bridge.{hpp,cpp}` | Fcitx5/IBus-independent wrapper over `chime-ffi` plus JSON decoding and modifier-tap state machine (also used by the IBus frontend) |
| Shared voice host | `linux/common/src/chime_voice_host.{hpp,cpp}` | Hold-to-talk microphone capture, `chime_voice_*` session orchestration, primary-selection rewrite worker client (used by both Fcitx5 and IBus) |
| JSON parser | `linux/common/src/json.{hpp,cpp}` | Dependency-free `EngineResponse` parser |
| Tests | `linux/fcitx5/tests/chime_bridge_test.cpp` | Headless bridge/state-machine tests (`ctest`) |
| Addon metadata | `linux/fcitx5/data/chime.conf`, `chime-inputmethod.conf` | Fcitx5 addon + `Chime 拼音` input-method registration |

The addon loads the engine with `chime_engine_new_default`, so on Linux Chime stores its data in
standard XDG locations:

- Config: `${XDG_CONFIG_HOME:-~/.config}/chime/config.toml`
- Data: `${XDG_DATA_HOME:-~/.local/share}/chime/` (`user_store.db`, optional `dicts/`, `packs/`, `neural/`)
- Cache: `${XDG_CACHE_HOME:-~/.cache}/chime/`
- Runtime: `${XDG_RUNTIME_DIR:-/run/user/$UID}/chime/`

## Build and install

Requirements:

- Rust toolchain matching `rust-toolchain.toml` (install via [rustup](https://rustup.rs/) if your
  distro's `cargo` is older)
- CMake >= 3.20, a C++20 compiler, `pkg-config`, `jq`
- Fcitx5 5.1.7+ development headers/libraries (for example Ubuntu 24.04 or newer) (`Fcitx5Core`, `Fcitx5Config`, `Fcitx5Utils`)

The build links the `chime-ffi` **static** library built with
`--no-default-features --features rewrite-cpu,voice-cpu,neural-cpu` (Apple MLX code is compiled
out on Linux; `rewrite-cpu` enables the portable CPU rewrite model/worker, `voice-cpu` enables the
portable CPU voice worker, `chime_voice_*` protocol/coordinator/in-process FFI, and transcript
polishing, while `neural-cpu` enables the portable CPU reranker). Pass
`-DCHIME_ENABLE_NEURAL_CPU=OFF` to CMake to build a smaller rerank-free addon.

### Arch Linux

```bash
sudo pacman -S --needed base-devel cmake pkgconf jq fcitx5 fcitx5-chinese-addons \
  fcitx5-gtk fcitx5-qt fcitx5-configtool rust
# If the distro Rust is older than rust-toolchain.toml, install rustup and use `rustup toolchain install`

# From the repository root:
make fcitx5-test          # builds libchime_ffi.a, addon, and runs headless bridge tests
sudo make fcitx5-install  # installs prebuilt files (no build/rustup under sudo):
                          #   /usr/lib/fcitx5/libchime-fcitx5.so
                          #   /usr/lib/fcitx5/chime/chime-voice-worker
                          #   /usr/lib/fcitx5/chime/chime-rewrite-worker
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
sudo apt install build-essential cmake pkg-config jq \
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
make fcitx5-e2e     # headless Fcitx5 D-Bus end-to-end tests (needs dist/core.imedict)
make fcitx5-install # install prebuilt files (run fcitx5-build first; safe under sudo)
make fcitx5-clean   # remove linux/fcitx5/build
make linux-core-dict # fetch/verify core.imedict from the release zip
make linux-deb      # build dist/packages/chime-fcitx5_*.deb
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
| Grid navigation | `Down` expands candidates into 5-row grid pages: the first `Down` opens the grid, each further `Down` moves to the next row (5 candidates, labels `1`–`5`), `Up` moves back, `Left`/`Right` move within a row, and `1`–`5` or clicking selects the visible cell |
| Toggle English mode | Clean tap of **Left or Right Shift** (default `both_shift`); in English mode keys pass through to the app and the status shows `拼 (英)` |
| Toggle punctuation | `Ctrl + .` switches full-width Chinese punctuation on/off |
| Voice dictation | Hold **Right Ctrl** (configurable via `[voice] linux_hotkey`) and speak; release to transcribe and insert the text. `Escape` while recording cancels. |
| Selected-text voice rewrite | Select text in an app so it becomes the primary selection, then hold the voice hotkey and speak the rewrite instruction; release to replace with the rewritten text (requires rewrite model pack) |
| Ghost completion | Not accepted on Linux yet: hidden idle `Tab` suggestions are suppressed so `Tab` always reaches the application (no ghost preview is drawn yet) |

Configuration lives in `~/.config/chime/config.toml` and is shared with the engine (scheme, fuzzy
Pinyin, Pangu spacing, candidate layout, paging shortcuts, `english_toggle_key`, etc.). The addon
watches the file's modification time and hot-reloads `config.toml` (including
`english_toggle_key`) on the next key press or input-method activation; no Fcitx restart is needed.
On Linux there is no Fcitx settings panel for these options yet.

### Voice dictation and selected-text rewrite

The addon ships a shared voice host that is disabled until `[voice] enabled = true` is set in
`~/.config/chime/config.toml` (config changes are hot-reloaded; no restart needed). The default
Linux hold-to-talk key is **Right Ctrl**:

```toml
[voice]
enabled = true
linux_hotkey = "right_control"   # left/right/both control|alt|shift; "none" disables
max_record_secs = 600
output_style = "light_clean"
auto_unload_idle = false
```

Voice input needs:

1. **Audio capture tool**: `parec` (PipeWire/PulseAudio), `arecord` (ALSA) or `pw-record`
   (PipeWire). Or set `CHIME_AUDIO_CAPTURE_CMD` to a shell command that writes raw 16 kHz mono
   S16LE PCM to stdout.
2. **Voice model pack** in `${XDG_DATA_HOME:-~/.local/share}/chime/models/voice/` containing
   `voice_config.json`, `model.safetensors`, `vocab.json`, and `merges.txt`. Override the
   directory with `CHIME_VOICE_MODEL_DIR`.
3. **Rewrite model pack** (only for selected-text rewrite) in
   `${XDG_DATA_HOME:-~/.local/share}/chime/models/rewrite/` containing `config.json`, tokenizer
   files, and `model.safetensors`. Override with `CHIME_REWRITE_MODEL_DIR`.
4. Optional selected-text capture: primary selection is read with `wl-paste --primary`
   (Wayland), `xclip`, or `xsel`. Override with `CHIME_PRIMARY_SELECTION_CMD`.

Behaviour:

- Hold the hotkey, speak, release. The preedit shows progress (`语音录音中…`, then
  `语音识别中…` / `语音改写中…`), and the final text is committed to the focused client.
- If primary selection is non-empty when recording starts, the transcript is treated as a
  rewrite instruction for that selected text and the rewritten result is committed. Otherwise
  the transcript is inserted directly.
- Release before 300 ms (or cancel with `Escape`, switching input contexts, or entering a
  password field) commits nothing.
- On Fcitx5 `>= 5.1.9` the worker wakes the UI through `EventDispatcher`; older builds
  (Ubuntu 24.04 ships 5.1.7) poll the main loop every 25 ms only while rerank or voice work is
  active, so the same paths work without upgrading system Fcitx5.
- On Linux the CPU voice backend supports live streaming previews while recording (enabled by
  default via `[voice] live_preview = true`, matching macOS). Audio is captured incrementally to
  a temporary file and streamed to the worker; a background preview thread decodes the growing
  window and emits `Partial` updates, cooperatively cancelled on release so key-up finalization
  is not blocked. Previews are shown in the preedit; the final transcript is committed on
  release. Worker binaries are installed under `/usr/lib/fcitx5/chime/` (Arch) or the multiarch
  equivalent; set `CHIME_VOICE_WORKER` / `CHIME_REWRITE_WORKER` to override their paths.

### Shift-tap vs Fcitx trigger keys (important)

Chime's inline English toggle is a **clean modifier tap** (`english_toggle_key`, default
`both_shift`). Fcitx itself can also react to Shift taps when a Shift-only trigger is configured,
for example Omarchy's default:

```ini
[Hotkey/TriggerKeys]
2=Shift+Shift_L
```

In that case tapping Left Shift switches Fcitx to `keyboard-us` (status `en`) instead of
toggling Chime inline English (`拼 (英)`). Typed English then bypasses Chime completely, so
`english_auto_correct` and its undo cannot trigger.

To let Chime own the Shift tap, remove Shift-only triggers in `~/.config/fcitx5/config` and use
another group-switch shortcut if desired (for example `Control+space`):

```ini
[Hotkey]
AltTriggerKeys=

[Hotkey/TriggerKeys]
0=Zenkaku_Hankaku
```

Restart Fcitx5 after changing the config. Verify the status shows `拼 (英)` after tapping Shift
(not plain `en`); then `Teh` + Space in a non-terminal app should produce `The ` and the toast
`Teh → The` (Fcitx5 >= 5.1.11 uses the native custom toast; Ubuntu 24.04's 5.1.7 shows the same
replacement hint in the input panel's aux-up row for 1.6 s). The Debian package ships an example environment
file, and `packaging/linux/README.md` documents the same setup.

## Known limitations

- **Optional CPU neural rerank (experimental)**: the Linux build includes the pure-Rust
  `neural-cpu` backend. It stays in Stage-1 mode until a compatible text reranker bundle
  (`config.json`, `vocab.json`, `model.safetensors`) is placed in
  `${XDG_DATA_HOME:-~/.local/share}/chime/neural/` (or `<resources>/neural/`), and then scores
  candidates asynchronously on a background worker so keystrokes stay on the Stage-1 path.
  Completed reranks are pushed back via the wake callback and applied when Fcitx5 polls: on
  Fcitx5 `>= 5.1.9` through `EventDispatcher`, and on older builds (such as Ubuntu 24.04's
  5.1.7) through a 25 ms main-loop timer that runs only while async work is pending. The worker
  reuses a per-prefix KV cache across candidates and calls, debounces a typing burst (60 ms
  quiet, capped at 200 ms) to the latest generation per session, and runs on one background
  thread. Missing or invalid bundles fall back to Stage-1 automatically. Pinyin-conditioned
  (`pinyin_char_v1`) bundles are not supported by this plain-text scoring path.
- **CPU rerank benchmark**: on the full v0.30.0 base bundle (Qwen3 12L, hidden 1024, 4-bit
  group-64 affine weights, vocab 36864), the `bench_rerank` example on a Ryzen 7 4800H release
  build reports ~256 ms load, ~66 ms for a warm same-prefix batch (10-token prefix, 6 candidates),
  and ~120–147 ms after a changed prefix. Quantized linear algebra uses runtime-dispatched
  AVX2/FMA with rayon row parallelism and a portable scalar fallback; keystrokes remain on the
  Stage-1 path while a batch runs.
- **Voice dictation and selected-text rewrite (CPU backend)**: frontends now wire hold-to-talk
  voice dictation and primary-selection rewrite through the shared Linux voice host and bundled
  `chime-voice-worker` / `chime-rewrite-worker` binaries. Install the rerank, voice, and rewrite
  packs with `packaging/linux/install-models.sh` (or copy them under
  `${XDG_DATA_HOME:-~/.local/share}/chime/{neural,models/voice,models/rewrite}`); there is no
  in-app downloader or settings GUI. CPU voice supports live streaming `Partial` previews
  (no cross-preview acoustic preview cache, `BI-12L` rescuer, or neural Pass-2 delivery yet;
  decoding-time hotword trie logit biasing and the shared deterministic final polish pipeline
  are supported). Selected-text
  rewrite relies on the X11/Wayland primary selection; apps that do not expose a selection there
  require `CHIME_PRIMARY_SELECTION_CMD`. Voice wake delivery uses `EventDispatcher` on Fcitx5
  `>= 5.1.9` and the same 25 ms main-loop polling fallback on older builds.
- **CPU voice/rewrite latency (real-model acceptance)**: on a Ryzen 7 4800H release build, the
  standard 0.6B voice pack transcribes a ~2 s utterance in ~1.4–1.6 s and selected-text rewrite
  takes ~11–13 s end to end (see [`docs/linux-acceptance.md`](linux-acceptance.md)). Runtime uses
  AVX2/FMA kernels when available with a portable scalar fallback, rayon row parallelism, chunked
  batched prefill, and batched audio/decoder frames; a 128-token rewrite prefill is ~3.2 s
  (`bench_generate`). Real-model headless acceptance passes 18 checks on Fcitx5 and 15 on IBus.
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
- **Config UI**: use the optional `chime-settings` GTK4 + libadwaita window
  ([`linux-settings.md`](linux-settings.md), covers input/voice/model download) or edit
  `~/.config/chime/config.toml` manually; there is no Fcitx5-native settings panel.
- **IBus frontend**: a native IBus engine now covers stock Ubuntu/GNOME and other IBus desktops;
  see [`docs/linux-ibus.md`](linux-ibus.md). Only one input framework (Fcitx5 or IBus) should be
  active in a session at a time.

## Packaging and CI

- `packaging/linux/README.md` documents manual install, desktop environment, dictionary fetching,
  Shift-trigger setup, and verification for both Linux hosts.
- `packaging/aur/PKGBUILD` (AUR `-git` package) installs the Fcitx5 addon, Fcitx5 metadata, and
  `core.imedict`; `packaging/aur/ibus/PKGBUILD` packages the IBus engine.
- `packaging/debian/build-deb.sh` builds the Fcitx5 `.deb` with `core.imedict`;
  `packaging/debian/build-ibus-deb.sh` builds the IBus `.deb`.
- `packaging/linux/fetch-core-dict.sh` / `make linux-core-dict` download and checksum-verify the
  full dictionary from the matching release app zip (or use `make build-core-dict`).
- `.github/workflows/ci.yml` has Linux portable, Fcitx5, and IBus jobs (`make fcitx5-test`,
  `make fcitx5-e2e`, `make ibus-test`, `make ibus-e2e`).

## Smoke-test checklist

Run the automated headless suites first:

```bash
make fcitx5-test    # bridge/unit tests
make linux-core-dict  # if dist/core.imedict is missing
make fcitx5-e2e     # isolated Fcitx5 D-Bus end-to-end test (needs fcitx5, dbus-run-session, python3-gi)
```

The Fcitx5 E2E suite (35 checks) covers Pinyin preedit/candidates, Space/digit selection, expanded
grid paging/Up/Right/selection, Shift-tap inline English autocorrect + Backspace undo, `Ctrl+.`
punctuation toggle, password-field suppression/recovery, non-SurroundingText fallback, and voice
dictation / selected-text rewrite / Escape cancel driven by isolated fake workers and capture.
Still verify real desktop integrations (X11/Wayland, GTK/Qt apps, multiple apps, and real voice /
rewrite model packs) manually:

| Area | Steps | Expected |
| --- | --- | --- |
| Load | Restart Fcitx5, open `fcitx5-configtool` | **Chime 拼音** is listed; logs show `Loaded addon chime` |
| Typing | Type `nihao` in a text editor/browser | Preedit `ni'hao`, candidate `你好` |
| Commit | Press `Space` (and separately `1`) | `你好` is inserted; preedit clears |
| Candidate selection | Type `zhongguo`, click candidate 2 in panel | Clicked candidate commits; composition clears |
| Paging / grid | Type `shijie`, press `Down`; press `Down` again; `Up`; `Right`; click a cell | First Down opens grid; further Down/Up move rows; Right moves within row; clicked cell commits |
| Raw commit / cancel | Compose and press `Enter`; compose and press `Escape` | `Enter` commits raw letters; `Escape` cancels composition |
| English toggle | Tap Left Shift once, type `hello`, tap Left Shift again | Status shows `拼 (英)`; `hello` goes to app; second tap returns to Chinese |
| English auto-correct | In a non-terminal app, tap Shift to enter `英`, type `Teh` then `Space`; press `Backspace` once | `Teh ` becomes `The ` (toast `Teh → The`); immediate Backspace restores `Teh` (terminals are excluded by design) |
| Voice dictation | Install model packs and enable `[voice] enabled = true`; in a text field hold Right Ctrl, say a phrase, release | Preedit shows `语音录音中…` then `语音识别中…`; transcript is committed at the cursor |
| Voice rewrite | Select text in an app (so it becomes primary selection), hold Right Ctrl, speak an instruction, release | Preedit shows `语音改写中…`; rewritten text replaces the committed selection |
| Voice cancel | Hold Right Ctrl, then press `Escape` before release | Recording stops; nothing is committed |
| Punctuation | In Chinese mode press `.`; press `Ctrl + .`; press `.` again | First commits `。`; after toggle, `.` commits ASCII `.` |
| Password field | Focus a password field (e.g. login prompt) | No candidates/preedit; keystrokes reach the field unchanged |
| Context sync | Type `我有` then `100` with Pangu spacing enabled | Spacing behavior matches `chime_core` / macOS (when client provides surrounding text) |
| Multi-app | Switch between two apps while composing | Composition state stays per input context; no stale preedit in the other app |
| X11 + Wayland | Repeat typing/commit/English/punctuation in both session types | Works in both; Fcitx5 frontends installed for GTK/Qt apps |

### Troubleshooting

- **Chime not listed after install / old behavior after updating**: confirm the library and
  config files exist under `${FCITX_INSTALL_ADDONDIR}` and `${FCITX_INSTALL_PKGDATADIR}` (inspect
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
- **Voice/rewrite says the model is missing or incomplete**: install the packs with
  `packaging/linux/install-models.sh --set voice` or `--set rewrite`, or point
  `CHIME_VOICE_MODEL_DIR` / `CHIME_REWRITE_MODEL_DIR` at a complete pack (`voice_config.json` +
  `model.safetensors` for voice; `config.json` + `model.safetensors` + optional LoRA for rewrite).
  Missing `parec`/`arecord`/`pw-record` can be replaced with `CHIME_AUDIO_CAPTURE_CMD`.

## Troubleshooting builds

- `cmake` cannot find `Fcitx5Core`: install the Fcitx5 development package for your distro.
- `cargo` reports a toolchain mismatch: run `rustup toolchain install` from the repository root or
  `rustup override set` as needed.
- If Cargo target artifacts live somewhere else, pass
  `-DCHIME_FFI_TARGET_DIR=/path/to/target` to CMake (the Makefile passes the workspace Cargo target
  directory automatically).

## Status and next steps

Phase 3 of `docs/adr/0001-linux-port-and-compute-backend.md` delivered the Fcitx5 host and bridge
tests. Phase 6 adds packaging (`packaging/aur/PKGBUILD`, `packaging/debian/build-deb.sh`,
`packaging/linux/`), Linux CI (`linux-fcitx5` job), a checksum-verifying dictionary fetcher, and
the headless Fcitx5 D-Bus end-to-end suite (`make fcitx5-e2e`). The companion IBus frontend now
shares `linux/common/src/chime_bridge.*` and has its own build, packaging, CI, and headless E2E
coverage (`docs/linux-ibus.md`). The Fcitx5 addon supports Fcitx5 `>= 5.1.7` (Ubuntu 24.04 ships
5.1.7); async rerank and voice/rewrite work on 5.1.7 through the main-loop polling fallback;
autocorrect/undo/voice-error feedback uses native custom toasts on Fcitx5 `>= 5.1.11` and
auto-hidden aux-up notices on older releases.

Remaining follow-up work:

- Physical-desktop verification on stock Ubuntu/GNOME Wayland, Qt/Electron apps, and a real
  microphone (clean Ubuntu 24.04 `.deb` build/co-install, installed-package fake and real-model
  suites, and a real GTK3 X11 smoke test are verified; see
  [`docs/linux-acceptance.md`](linux-acceptance.md)).
- CPU/streaming voice parity follow-ups (cross-preview acoustic preview cache, `BI-12L`
  rescuer, neural Pass-2 delivery); live streaming `Partial` previews, the voice/rewrite
  frontend integration, portable CPU workers, and optimized AVX2 / rayon CPU backend are now
  available.

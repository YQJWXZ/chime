# Chime on Linux (IBus)

This guide covers the native **IBus** engine for Chime (`linux/ibus/`), aimed at stock
Ubuntu/GNOME and other IBus-based desktops. It reuses the same portable Rust `chime-ffi` library
and shared Linux bridge (`linux/common/`) as the Fcitx5 frontend, so configuration and data are
interchangeable between the two hosts.

The engine ships **keyboard Pinyin** (Stage-1 lattice/lexicon decoding + local user history), the
optional pure-Rust **CPU neural reranker**, the portable **CPU rewrite model/worker** in
`chime-rewrite`, and the portable **CPU Qwen3-ASR engine** (`chime-compute-cpu` +
`chime-voice`). The IBus engine now integrates **hold-to-talk voice dictation** and
**selected-text voice rewrite** through the shared Linux voice host
(`linux/common/src/chime_voice_host.{hpp,cpp}`), spawning the bundled `chime-voice-worker` /
`chime-rewrite-worker` binaries. Model packs are not downloaded automatically and there is no
settings GUI; see [Voice dictation and selected-text rewrite](#voice-dictation-and-selected-text-rewrite)
and [Known limitations](#known-limitations). For the Fcitx5 frontend see
[`linux-fcitx5.md`](linux-fcitx5.md).

## What is included

| Component | Path | Purpose |
| --- | --- | --- |
| IBus engine process | `linux/ibus/src/chime_ibus_engine.{hpp,cpp}` | GObject IBus engine: sessions, preedit, lookup table/aux UI, surrounding-text sync, async wake polling |
| Key mapping | `linux/ibus/src/chime_ibus_keymap.{hpp,cpp}` | IBus keysym/modifiers → shared Chime key representation |
| Entry point | `linux/ibus/src/chime_ibus_main.cpp` | Headless IBus daemon client; registers `chime` engine |
| Component manifest | `linux/ibus/data/chime.xml.in` | `/usr/share/ibus/component/chime.xml` |
| Shared bridge | `linux/common/src/chime_bridge.{hpp,cpp}` | Fcitx/IBus-independent wrapper over `chime-ffi`, JSON decoder, modifier-tap state machine |
| Shared voice host | `linux/common/src/chime_voice_host.{hpp,cpp}` | Hold-to-talk microphone capture, `chime_voice_*` session orchestration, primary-selection rewrite worker client (used by both Fcitx5 and IBus) |
| Tests | `linux/ibus/tests/chime_ibus_test.cpp`, `ibus_e2e_test.py` | Unit test (`ctest`) + isolated IBus D-Bus end-to-end suite |

The engine loads `core.imedict` from `$CHIME_RESOURCES_DIR`, `<prefix>/share/ibus/chime`, or
`$XDG_DATA_HOME/chime` (default `~/.local/share/chime`). Configuration lives in
`$XDG_CONFIG_HOME/chime/config.toml` (`~/.config/chime/config.toml`).

## Build and test

Requirements:

- Rust toolchain matching `rust-toolchain.toml`
- CMake >= 3.20, a C++20 compiler, `pkg-config`, `jq`
- IBus development files (`ibus-1.0.pc`, headers, `libibus-1.0`)
- For headless E2E: `ibus` daemon, `dbus-run-session`, `python3-gi` with the IBus GIR typelib
  (`gir1.2-ibus-1.0` on Debian/Ubuntu)

The build links `chime-ffi` as a static library built with
`--no-default-features --features rewrite-cpu,voice-cpu,neural-cpu` (Apple MLX code compiled out;
portable CPU rewrite model/worker, portable CPU voice worker + `chime_voice_*` protocol/FFI,
transcript polishing, and optional CPU reranker enabled). Pass
`-DCHIME_ENABLE_NEURAL_CPU=OFF` to CMake for a smaller rerank-free engine.

### Arch Linux

```bash
sudo pacman -S --needed base-devel cmake pkgconf jq ibus libibus \
  rust dbus python-gobject
# If the distro Rust is older than rust-toolchain.toml, install rustup instead.

make ibus-build
make ibus-test       # ctest: keymap + modifier state
make ibus-e2e        # needs dist/core.imedict; isolated ibus-daemon D-Bus test
sudo make ibus-install
```

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config jq \
  libibus-1.0-dev ibus gir1.2-ibus-1.0 \
  dbus python3-gi gir1.2-glib-2.0
# Install Rust with rustup (matching rust-toolchain.toml).

make ibus-build
make ibus-test
make linux-core-dict  # if dist/core.imedict is missing
make ibus-e2e
sudo make ibus-install
```

> Never build under `sudo`: root's `$HOME` can make `rustup` install the pinned toolchain again
> and keep a separate Cargo cache. Build as your normal user, then run `sudo make ibus-install`.

The Make targets configure CMake with `CMAKE_INSTALL_PREFIX=/usr`; override with
`make ibus-install IBUS_PREFIX=/usr/local` or install into a custom prefix by configuring
`cmake -S linux/ibus -B linux/ibus/build -DCMAKE_INSTALL_PREFIX="$HOME/.local"` then
`cmake --build ... --parallel && cmake --install ...`. `IBus` finds component XML on its default
search path or through `IBUS_COMPONENT_PATH`.

Useful commands:

```bash
make ibus-build    # configure + build engine and unit test
make ibus-test     # build + run ctest
make ibus-e2e      # isolated IBus D-Bus end-to-end suite
make ibus-install  # install prebuilt files (run ibus-build first; safe under sudo)
make ibus-clean    # remove linux/ibus/build
make linux-ibus-deb # build dist/packages/chime-ibus_*.deb
```

### Install layout

With `IBUS_PREFIX=/usr` on Arch:

| Path | Purpose |
| --- | --- |
| `/usr/lib/ibus/chime-ibus-engine` | Engine executable (on multiarch Debian: `/usr/lib/<triplet>/ibus/`) |
| `/usr/lib/ibus/chime/chime-voice-worker` | Portable CPU voice worker (multiarch equivalent under `lib/<triplet>/ibus/chime/`) |
| `/usr/lib/ibus/chime/chime-rewrite-worker` | Portable CPU rewrite worker (NDJSON over stdin/stdout) |
| `/usr/share/ibus/component/chime.xml` | IBus component registration; `exec` points at the installed engine |
| `/usr/share/ibus/chime/core.imedict` | Full offline Chinese lexicon (optional but strongly recommended) |
| `/usr/share/doc/chime-ibus/` | Docs, license, notice |

Override the engine directory with
`-DCHIME_IBUS_ENGINE_INSTALL_DIR=lib/ibus` (relative to the install prefix). Without
`core.imedict` the engine falls back to the tiny built-in unit-test seed and candidate quality is
poor; run `make linux-core-dict` or extract `core.imedict` from an official release zip
(`make build-core-dict` builds it locally).

## Enable in IBus

1. Install the engine and dictionary (`sudo make ibus-install`).
2. Restart IBus so it rescans component XML:
   ```bash
   ibus restart
   # or log out/in
   ```
3. Check discovery:
   ```bash
   ibus list-engine | grep -i chime
   ```
4. Select the engine:
   ```bash
   ibus engine chime
   ```
   or open `ibus-setup` → **Input Method** → **Add** → search for **Chime Pinyin** / `chime`,
   add it, and switch with IBus's shortcut (default `Super+Space` / `Ctrl+Space` depending on
   desktop).
5. Type `nihao` in a text field: preedit shows `ni'hao`, candidates include `你好`, and `Space`
   or `1` commits it.

On GNOME the IBus daemon is normally started automatically. For other X11/Wayland setups start
`ibus-daemon -drx` from your session and ensure the applications are configured for IBus when
needed:

```ini
GTK_IM_MODULE=ibus
QT_IM_MODULE=ibus
XMODIFIERS=@im=ibus
```

IBus uses its own trigger keys (commonly `Ctrl+Space` or `Super+Space`), so it does not conflict
with Chime's clean Left/Right-Shift tap toggle for inline English. Avoid running Fcitx5 and IBus
as active input frameworks at the same time.

## Using Chime via IBus

| Action | Keys / behavior |
| --- | --- |
| Type Pinyin | `nihao`, `zhongguo`, `wo'men`, abbreviations like `zgr` |
| Choose candidate | `Space` or `1`–`9`; click a row in the IBus candidate panel |
| Move / page candidates | `Left` / `Right` / `Up` / `Down`; `PageUp` / `PageDown` and configured paging keys |
| Commit raw input / cancel | `Enter` while composing / `Escape` |
| Delete / edit | `Backspace` |
| Grid navigation | `Down` opens the 5×5 grid; each further `Down` shows the next 5-candidate row, `Up` returns, `Left`/`Right` move in the row, labels are `1`–`5`, and digits or candidate clicks select the visible cell |
| Toggle inline English | Clean tap of **Left or Right Shift** (`english_toggle_key`, default `both_shift`); status toast shows `拼 (英)`, and a second tap returns to `拼 (中)` |
| Toggle punctuation | `Ctrl + .` switches full-width Chinese punctuation (`。，`) vs ASCII (`.,`) |
| Voice dictation | Hold **Right Ctrl** (configurable via `[voice] linux_hotkey`) and speak; release to transcribe and insert text. `Escape` while recording cancels. |
| Selected-text voice rewrite | Select text so it becomes the primary selection, hold the voice hotkey, speak the rewrite instruction; release inserts the rewritten text (requires rewrite model pack) |
| Ghost completion | Not accepted on Linux yet: hidden idle `Tab` suggestions are suppressed so `Tab` always reaches the application |

IBus UI notes:

- Preedit uses `UpdatePreeditText`; candidate pages use `UpdateLookupTable` with labels
  `1`–`N`; candidate clicks call the engine's `CandidateClicked` handler.
- Status/autocorrect toasts use `UpdateAuxiliaryText` and auto-hide after ~1.6 s. Mode toggles
  show `拼 (英)` / `拼 (中)`; autocorrect shows e.g. `Teh → The`.
- Inline English auto-correct/undo calls `DeleteSurroundingText` when the client advertises
  SurroundingText; otherwise the engine forwards synthesized Backspace events. Terminals and
  sensitive fields keep their normal behavior (same engine rules as macOS/Fcitx5).
- `config.toml` is hot-reloaded on the next key press or focus-in (config file mtime watch), so
  `english_toggle_key` and other settings apply without restarting IBus.
- Password/PIN/hidden-text content types (`SetContentType`) suppress preedit, candidates, and
  commits until a normal text field is focused.

## Voice dictation and selected-text rewrite

IBus uses the same shared voice host and configuration as Fcitx5. Add this to
`~/.config/chime/config.toml` (hot-reloaded on the next key press):

```toml
[voice]
enabled = true
linux_hotkey = "right_control"   # left/right/both control|alt|shift; "none" disables
max_record_secs = 600
output_style = "light_clean"
auto_unload_idle = false
```

Requirements:

1. Audio capture via `parec` (PipeWire/PulseAudio), `arecord` (ALSA), or `pw-record`; override
   with `CHIME_AUDIO_CAPTURE_CMD` (shell command writing 16 kHz mono S16LE PCM to stdout).
2. Voice model pack in `${XDG_DATA_HOME:-~/.local/share}/chime/models/voice/` (`voice_config.json`,
   `model.safetensors`, `vocab.json`, `merges.txt`); override with `CHIME_VOICE_MODEL_DIR`.
3. Rewrite model pack in `${XDG_DATA_HOME:-~/.local/share}/chime/models/rewrite/` (`config.json`,
   tokenizer files, `model.safetensors`) for selected-text rewrite; override with
   `CHIME_REWRITE_MODEL_DIR`.
4. Primary selection reader: `wl-paste --primary`, `xclip`, or `xsel`; override with
   `CHIME_PRIMARY_SELECTION_CMD`.

Hold Right Ctrl, speak, release: the preedit shows status (`语音录音中…` → `语音识别中…` /
`语音改写中…`) and the final text is committed. If primary selection is non-empty at recording
start, the transcript is used as a rewrite instruction for the selected text; otherwise it is
inserted directly. Escape, focus loss, a password field, or a sub-300 ms tap commits nothing.
Worker binaries are installed under `/usr/lib/ibus/chime/` (multiarch equivalent on Debian);
`CHIME_VOICE_WORKER` / `CHIME_REWRITE_WORKER` override their paths. CPU voice supports live
streaming `Partial` previews while recording (`[voice] live_preview = true` by default; no
cross-preview preview cache, `BI-12L` rescuer, or neural Pass-2 delivery yet). There is no
in-app downloader or settings GUI (use `packaging/linux/install-models.sh`). See [`linux-acceptance.md`](linux-acceptance.md) for measured
CPU latency and the real-model acceptance report.

## Known limitations

- **No custom candidate window**: IBus/integration panel renders candidates. The 5×5 grid is
  approximated as five 1×5 pages (one row at a time), not a simultaneous 5×5 window; labels are
  `1`–`5` per row.
- **Ghost completion has no preview**: hidden `Tab` suggestions are consumed without inserting
  text, so `Tab` always passes through.
- **Surrounding text is best-effort**: surrounding text is used when the client provides it;
  otherwise the engine tracks committed text itself and falls back to forwarded Backspaces for
  `replace_prev_chars`.
- **Optional CPU neural rerank**: same as the Fcitx5 host. A compatible text bundle
  (`config.json`, `vocab.json`, `model.safetensors`) in `$XDG_DATA_HOME/chime/neural/` (or
  `<resources>/neural/`) enables the background pure-Rust worker (parallel AVX2/scalar kernels)
  with prefix KV cache and 60 ms/200 ms typing debounce. Results are delivered via GLib idle/wake polling plus a 100 ms
  fallback poll while work is pending. Missing/invalid bundles fall back to Stage-1.
- **Voice dictation and selected-text rewrite (CPU backend)** — wired into IBus through the
  shared voice host; see [Voice dictation and selected-text rewrite](#voice-dictation-and-selected-text-rewrite).
  Install packs with `packaging/linux/install-models.sh` or the optional `chime-settings` GTK4
  app ([`linux-settings.md`](linux-settings.md)); packs live under
  `${XDG_DATA_HOME}/chime/{neural,models/voice,models/rewrite}`. CPU voice supports live streaming `Partial` previews
  (no cross-preview preview cache, `BI-12L` rescuer, or neural Pass-2 delivery yet;
  decoding-time hotword trie logit biasing and deterministic final polish are supported). Selected-text rewrite relies on the primary selection;
  apps that do not expose one require `CHIME_PRIMARY_SELECTION_CMD`.
- **CPU voice/rewrite latency (real-model acceptance)**: on a Ryzen 7 4800H release build, a ~2 s
  utterance transcribes in ~1.5 s and selected-text rewrite takes ~11–13 s end to end with the
  optimized portable CPU backend (AVX2/FMA runtime dispatch with scalar fallback, rayon row
  parallelism, batched prefill/audio/decoder); see
  [`docs/linux-acceptance.md`](linux-acceptance.md). Real-model headless acceptance passes 14 IBus
  checks (voice, rerank, rewrite, cancellation).
- **Linux host coverage**: the IBus frontend is tested headlessly against IBus D-Bus; real
  desktop re-testing across GNOME/Wayland/X11 and GTK/Qt apps is still recommended (see checklist).

## Packaging and CI

- `packaging/linux/README.md` covers shared Linux install, both hosts, dictionary fetching, and
  verification.
- `packaging/aur/ibus/PKGBUILD` (AUR `chime-ibus-git`) installs the IBus engine, component XML,
  and `core.imedict`. `packaging/aur/PKGBUILD` is the Fcitx5 package.
- `packaging/debian/build-ibus-deb.sh` builds a Debian/Ubuntu `chime-ibus_*.deb`;
  `packaging/debian/build-deb.sh` builds the Fcitx5 package.
- `.github/workflows/ci.yml` has Linux `linux-fcitx5` and `linux-ibus` jobs:
  `make ibus-test`, `make linux-core-dict`, `make ibus-e2e`, `make linux-ibus-deb`.

## Smoke-test checklist

```bash
make ibus-test
make linux-core-dict   # if dist/core.imedict is missing
make ibus-e2e          # requires ibus, dbus-run-session, python3-gi + IBus typelib
```

The automated E2E suite (41 checks) covers Pinyin preedit/candidates, Space/digit selection, grid
Down/Up/Right paging and grid digit selection, Shift-tap English mode + status toast, autocorrect
`Teh ` → `The ` with `DeleteSurroundingText`, Backspace undo, punctuation toggle, password-field
suppression/recovery, non-SurroundingText Backspace fallback, and voice dictation / selected-text
rewrite / Escape cancel through isolated fake workers and capture input.

After installing on a real desktop, verify:

| Area | Steps | Expected |
| --- | --- | --- |
| Discovery | Run `ibus restart`, `ibus list-engine`, `ibus-setup` | `chime` / **Chime Pinyin** is listed |
| Activation | Select `chime` (or add in `ibus-setup`), focus a text field | Engine starts; typing `nihao` shows preedit + `你好` candidate |
| Commit / selection | Press `Space`; repeat with `1`; click candidate 2 | Correct text commits and UI clears |
| Grid | Type `shijie`, press `Down`, `Down`, `Up`, `Right`, then a digit or click | Grid rows page, highlight moves horizontally, selected cell commits |
| English toggle | Tap Left Shift, type `hello`, tap Left Shift again | Status toast `拼 (英)` then `拼 (中)`; English passes through in English mode |
| Autocorrect | In a non-terminal app enter `英`, type `Teh` + `Space`, then `Backspace` | `The ` commits (toast `Teh → The` by delete-surrounding or forwarded Backspaces); Backspace undoes to `Teh` |
| Punctuation | Press `.`, then `Ctrl + .`, then `.` again | `。` commits first; after toggle ASCII `.` passes through |
| Password field | Focus a password prompt and type `nihao` | No preedit/candidates/commit; normal input recovers after leaving field |
| Multi-app | Switch between two apps while composing | Per-context composition; no stale preedit in the other app |
| Voice dictation | Install model packs and enable `[voice] enabled = true`; hold Right Ctrl, speak, release | Preedit shows recording/recognizing status; transcript commits at cursor |
| Voice rewrite | Select text (primary selection), hold Right Ctrl, speak instruction, release | Rewritten text commits; Escape cancels without inserting |
| Wayland/GNOME | Log in with GNOME/Wayland and repeat typing/commit/autocorrect | Engine selected by IBus; app receives commit/delete-surrounding signals |

## Troubleshooting

- **Engine not found**: confirm `/usr/share/ibus/component/chime.xml` exists and its `<exec>`
  points to an executable (`linux/ibus/build/chime-ibus-engine` for local tests). If you installed
  to a custom prefix, set `IBUS_COMPONENT_PATH` to its component directory, or copy the XML into
  a default IBus component directory. Run `ibus restart` after changes.
- **Engine starts but candidates are poor**: `dist/core.imedict` was not installed; check where
  `core.imedict` is present (`$CHIME_RESOURCES_DIR`, `<prefix>/share/ibus/chime`, or
  `$XDG_DATA_HOME/chime`).
- **`cmake` cannot find `ibus-1.0`**: install `libibus-1.0-dev` (Debian/Ubuntu) or `libibus` +
  `pkgconf` (Arch).
- **`python3-gi` E2E cannot import IBus**: install `gir1.2-ibus-1.0` (Debian/Ubuntu) or ensure
  `GI_TYPELIB_PATH` includes IBus's GIR directory (for example when using an extracted package
  tree via `IBUS_ROOT`).
- **Build under sudo / toolchain mismatch**: build as your normal user, then run
  `sudo make ibus-install`; ensure `cargo` matches `rust-toolchain.toml`.
- **Status toast never disappears**: it auto-hides after 1.6 s; any new engine response also
  replaces/hides it.
- **Voice/rewrite says the model is missing or incomplete**: install the packs with
  `packaging/linux/install-models.sh --set voice` or `--set rewrite`, or set
  `CHIME_VOICE_MODEL_DIR` / `CHIME_REWRITE_MODEL_DIR`; missing `parec`/`arecord`/`pw-record` can be
  replaced with `CHIME_AUDIO_CAPTURE_CMD`.
- **No result from `ibus engine chime`**: start `ibus-daemon` for the session and ensure only one
  input framework (IBus or Fcitx5) owns the session's input method.

## Status

This completes the second Linux host planned in
[`docs/adr/0001-linux-port-and-compute-backend.md`](adr/0001-linux-port-and-compute-backend.md)
(Phase 3: Fcitx5 first, IBus second). Both hosts share `linux/common/src/chime_bridge.*`, the
`core.imedict` lexicon, `config.toml`, and the shared Linux voice host
(`linux/common/src/chime_voice_host.{hpp,cpp}`). Both IBus and Fcitx5 now wire hold-to-talk voice
dictation and primary-selection rewrite through bundled `chime-voice-worker` /
`chime-rewrite-worker` binaries (Phase 5 frontend integration). Remaining Linux follow-ups are
community physical-desktop testing (GNOME/Wayland, Qt/Electron apps, real microphone), and
CPU/streaming voice parity (cross-preview preview cache, `BI-12L` rescuer, neural Pass-2
delivery). Live streaming `Partial` previews are now implemented for the portable CPU worker. The
`.deb` packages, installed-package suites, and a real GTK3 X11 smoke test are verified; see
[`docs/linux-acceptance.md`](linux-acceptance.md).

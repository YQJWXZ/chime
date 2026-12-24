# Chime on Linux (IBus)

This guide covers the native **IBus** engine for Chime (`linux/ibus/`), aimed at stock
Ubuntu/GNOME and other IBus-based desktops. It reuses the same portable Rust `chime-ffi` library
and shared Linux bridge (`linux/common/`) as the Fcitx5 frontend, so configuration and data are
interchangeable between the two hosts.

The engine ships **keyboard Pinyin** (Stage-1 lattice/lexicon decoding + local user history), the
optional pure-Rust **CPU neural reranker**, the portable **CPU rewrite model/worker** in
`chime-rewrite`, and the portable **CPU Qwen3-ASR engine** (`chime-compute-cpu` +
`chime-voice`). The portable Linux **voice worker** (`chime-voice-worker` / `chime_voice_worker_main`)
and `chime_voice_*` FFI protocol/coordinator are now wired to the CPU ASR backend. The IBus engine UI
still exposes keyboard Pinyin only; the voice/rewrite UI integration is not available yet. For the
Fcitx5 frontend see
[`linux-fcitx5.md`](linux-fcitx5.md).

## What is included

| Component | Path | Purpose |
| --- | --- | --- |
| IBus engine process | `linux/ibus/src/chime_ibus_engine.{hpp,cpp}` | GObject IBus engine: sessions, preedit, lookup table/aux UI, surrounding-text sync, async wake polling |
| Key mapping | `linux/ibus/src/chime_ibus_keymap.{hpp,cpp}` | IBus keysym/modifiers → shared Chime key representation |
| Entry point | `linux/ibus/src/chime_ibus_main.cpp` | Headless IBus daemon client; registers `chime` engine |
| Component manifest | `linux/ibus/data/chime.xml.in` | `/usr/share/ibus/component/chime.xml` |
| Shared bridge | `linux/common/src/chime_bridge.{hpp,cpp}` | Fcitx/IBus-independent wrapper over `chime-ffi`, JSON decoder, modifier-tap state machine |
| Tests | `linux/ibus/tests/chime_ibus_test.cpp`, `ibus_e2e_test.py` | Unit test (`ctest`) + isolated IBus D-Bus end-to-end suite |

The engine loads `core.imedict` from `$CHIME_RESOURCES_DIR`, `<prefix>/share/chime`, or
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
| `/usr/share/ibus/component/chime.xml` | IBus component registration; `exec` points at the installed engine |
| `/usr/share/chime/core.imedict` | Full offline Chinese lexicon (optional but strongly recommended) |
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
  `<resources>/neural/`) enables the single-thread pure-Rust worker with prefix KV cache and
  60 ms/200 ms typing debounce. Results are delivered via GLib idle/wake polling plus a 100 ms
  fallback poll while work is pending. Missing/invalid bundles fall back to Stage-1.
- **No voice ASR / rewrite UI / config UI**: voice dictation ASR and rewrite are not wired into the
  IBus UI, and there is no Chime settings window; edit `~/.config/chime/config.toml` manually. On
  the Rust side, `chime-rewrite` compiles its isolated worker protocol and portable CPU Qwen3
  generator (`model_cpu.rs`), and the tiny-model golden test matches the Metal path's `OK!` output.
  The portable CPU Qwen3-ASR engine now includes a framed `--voice-worker` loop (`worker_cpu.rs`),
  the `chime-voice-worker` helper binary, and the `chime_voice_worker_main` / `chime_voice_*`
  coordinator / `chime_voice_inprocess_*` FFI symbols. CPU worker output is **final-only** (no
  streaming preview cache, `BI-12L` rescuer, or neural Pass-2 delivery; decoding-time hotword trie
  logit biasing and deterministic final polish are supported), and frontend voice/rewrite UI
  integration remains pending. There is no model bundle downloader in the engine.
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

The automated E2E suite (34 checks) covers Pinyin preedit/candidates, Space/digit selection, grid
Down/Up/Right paging and grid digit selection, Shift-tap English mode + status toast, autocorrect
`Teh ` → `The ` with `DeleteSurroundingText`, Backspace undo, punctuation toggle, password-field
suppression/recovery, and non-SurroundingText Backspace fallback.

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
| Wayland/GNOME | Log in with GNOME/Wayland and repeat typing/commit/autocorrect | Engine selected by IBus; app receives commit/delete-surrounding signals |

## Troubleshooting

- **Engine not found**: confirm `/usr/share/ibus/component/chime.xml` exists and its `<exec>`
  points to an executable (`linux/ibus/build/chime-ibus-engine` for local tests). If you installed
  to a custom prefix, set `IBUS_COMPONENT_PATH` to its component directory, or copy the XML into
  a default IBus component directory. Run `ibus restart` after changes.
- **Engine starts but candidates are poor**: `dist/core.imedict` was not installed; check where
  `core.imedict` is present (`$CHIME_RESOURCES_DIR`, `<prefix>/share/chime`, or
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
- **No result from `ibus engine chime`**: start `ibus-daemon` for the session and ensure only one
  input framework (IBus or Fcitx5) owns the session's input method.

## Status

This completes the second Linux host planned in
[`docs/adr/0001-linux-port-and-compute-backend.md`](adr/0001-linux-port-and-compute-backend.md)
(Phase 3: Fcitx5 first, IBus second). Both hosts share `linux/common/src/chime_bridge.*`, the
`core.imedict` lexicon, and `config.toml`. The portable CPU rewrite model/worker, voice worker +
FFI protocol path, and shared voice polish pipeline are also built on Linux. Remaining Linux
follow-ups are community desktop testing (GNOME/Wayland and Qt apps), optional CPU rerank tuning on
full-size models, and frontend integration for voice/rewrite UI (Phase 5 follow-ups).

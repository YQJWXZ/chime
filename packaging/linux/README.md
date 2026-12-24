# Linux packaging and desktop integration

Chime ships two Linux input-method frontends backed by the same portable `chime-ffi` library
(`--no-default-features --features rewrite-cpu,voice-cpu,neural-cpu`; portable Rust + CPU rewrite
worker + transcript polishing + optional pure-Rust CPU reranker, no Apple MLX/Metal code) and
shared bridge (`linux/common/`):

- **Fcitx5 addon** (`linux/fcitx5/`) — `libchime-fcitx5.so`
- **IBus engine** (`linux/ibus/`) — `chime-ibus-engine`

The lexical dictionary `core.imedict` is platform-independent and is taken from the official
release zip. Both hosts share `~/.config/chime/config.toml` and the same XDG data directories,
so choose one input framework per session (do not run Fcitx5 and IBus as active input methods
simultaneously).

## What ships

| Host | Path | Purpose |
| --- | --- | --- |
| Fcitx5 | `/usr/lib/.../fcitx5/libchime-fcitx5.so` | Fcitx5 addon shared library |
| Fcitx5 | `/usr/lib/.../fcitx5/chime/chime-voice-worker` | Shared portable CPU voice worker (Fcitx5 package copy) |
| Fcitx5 | `/usr/lib/.../fcitx5/chime/chime-rewrite-worker` | Shared portable CPU rewrite worker (Fcitx5 package copy) |
| Fcitx5 | `/usr/share/fcitx5/addon/chime.conf` | Fcitx5 addon registration |
| Fcitx5 | `/usr/share/fcitx5/inputmethod/chime.conf` | Fcitx5 input-method metadata ("Chime 拼音") |
| IBus | `/usr/lib/ibus/chime-ibus-engine` (multiarch `lib/<triplet>/ibus/`) | IBus engine executable |
| IBus | `/usr/lib/ibus/chime/chime-voice-worker` | Shared portable CPU voice worker (IBus package copy) |
| IBus | `/usr/lib/ibus/chime/chime-rewrite-worker` | Shared portable CPU rewrite worker (IBus package copy) |
| IBus | `/usr/share/ibus/component/chime.xml` | IBus component registration with absolute engine path |
| Fcitx5 | `/usr/share/chime/core.imedict` | Full offline Chinese lexicon (Fcitx5 copy) |
| IBus | `/usr/share/ibus/chime/core.imedict` | Full offline Chinese lexicon (IBus copy) |
| Shared | `/usr/share/doc/<package>/` | Host docs, license, example environment file |

The two frontends install separate copies of the worker binaries under their own `lib` directory
and separate copies of `core.imedict` (`/usr/share/chime/` vs `/usr/share/ibus/chime/`) so the
`.deb`/AUR packages do not conflict when both are installed. Each binary has the compiled path
baked in; `CHIME_VOICE_WORKER` / `CHIME_REWRITE_WORKER` override it if needed.

## Install options

### 1. Manual install from source

First fetch or build the dictionary if `dist/core.imedict` is missing:

```bash
make linux-core-dict     # downloads core.imedict from the matching release zip
# or: make build-core-dict
```

**Fcitx5**

```bash
make fcitx5-build
sudo make fcitx5-install  # FCITX5_PREFIX defaults to /usr
systemctl --user restart fcitx5.service   # or restart Fcitx5 / log out-in
```

For a current-user-only install without root:

```bash
make fcitx5-build FCITX5_PREFIX="$HOME/.local"
make fcitx5-install FCITX5_PREFIX="$HOME/.local"
```

Fcitx5 must then search the user addon dir as well, for example
`export FCITX_ADDON_DIRS="$HOME/.local/lib/fcitx5:/usr/lib/fcitx5"` (adjust the system path for
multiarch distros). The addon finds `$HOME/.local/share/chime/core.imedict` via XDG data paths.

**IBus**

```bash
make ibus-build
sudo make ibus-install    # IBUS_PREFIX defaults to /usr
ibus restart             # or log out/in so IBus rescans component XML
ibus list-engine | grep -i chime
ibus engine chime        # or add "Chime Pinyin" in ibus-setup
```

For a current-user-only install into `$HOME/.local`, configure CMake with that prefix and make
the component XML discoverable via `IBUS_COMPONENT_PATH` (see `docs/linux-ibus.md`). For the
standard `/usr` install, no extra environment is needed. IBus uses its own trigger keys
(typically `Ctrl+Space`/`Super+Space`) and does not conflict with Chime's Shift-tap English toggle.

### 2. AUR (Arch Linux)

- Fcitx5 package: `packaging/aur/PKGBUILD` (`chime-fcitx5-git`)
  ```bash
  cd packaging/aur
  makepkg -si
  ```
- IBus package: `packaging/aur/ibus/PKGBUILD` (`chime-ibus-git`)
  ```bash
  cd packaging/aur/ibus
  makepkg -si
  ```

Both PKGBUILDs fetch the full `core.imedict` during `prepare()`. They are `-git` packages
tracking the Linux port branch (`feat/linux-port` on the fork); update `_repo`/branch entries
once merged upstream.

### 3. Ubuntu / Debian `.deb`

- Fcitx5 package:
  ```bash
  packaging/debian/build-deb.sh
  sudo apt install ./dist/packages/chime-fcitx5_*_amd64.deb
  ```
  Depends on `fcitx5 (>= 5.1.7)`, `fcitx5-chinese-addons`, and recommends GTK/Qt frontends.
- IBus package:
  ```bash
  packaging/debian/build-ibus-deb.sh
  sudo apt install ./dist/packages/chime-ibus_*_amd64.deb
  ```
  Depends on `ibus` and `libibus-1.0-5`; includes the engine, component XML, and `core.imedict`.

Build the `.deb` on the target distribution (or in a container for it) so the frontend links
against that release's libraries; Ubuntu 24.04 ships Fcitx5 5.1.7 and IBus 1.5.x.

### 4. Desktop session environment

For Fcitx5 on Wayland compositors, copy `packaging/linux/90-fcitx5-chime.conf` to
`/etc/environment.d/` or `~/.config/environment.d/` (and ensure the compositor starts Fcitx5):

```ini
XMODIFIERS=@im=fcitx
GTK_IM_MODULE=fcitx
QT_IM_MODULE=fcitx
SDL_IM_MODULE=fcitx
```

Install the GTK/Qt frontends (`fcitx5-frontend-gtk3`, `fcitx5-frontend-gtk4`,
`fcitx5-frontend-qt5` on Debian; `fcitx5-gtk`, `fcitx5-qt` on Arch).

For IBus, stock GNOME starts IBus automatically; on other sessions start `ibus-daemon -drx` and
set the following where applications do not pick IBus up themselves:

```ini
GTK_IM_MODULE=ibus
QT_IM_MODULE=ibus
XMODIFIERS=@im=ibus
```

## Fcitx configuration: avoid stealing the Shift tap

Chime uses a clean modifier tap for `english_toggle_key` (default `both_shift`). Fcitx's
default/Omarchy-hotkey config may bind `Shift+Shift_L` (or `AltTriggerKeys=Shift_L`) as a
"switch input method" trigger. That conflicts: tapping Left Shift switches to `keyboard-us`
instead of toggling Chime inline English, so `english_auto_correct` never runs.

In `~/.config/fcitx5/config`, remove bare-Shift triggers:

```ini
[Hotkey]
AltTriggerKeys=

[Hotkey/TriggerKeys]
0=Zenkaku_Hankaku
```

Use another Fcitx group-switch shortcut if needed, such as `Control+space` via
`TriggerKeys` / `EnumerateForwardKeys`, and keep Shift taps for Chime. Restart Fcitx after editing.
When Shift tap works, the Chime status reads `拼 (英)` (not `en` from `keyboard-us`).

IBus does not normally bind bare Shift taps, so the default Chime configuration works without
extra hotkey changes.

## Voice dictation and selected-text rewrite

Both frontends integrate the shared Linux voice host (`linux/common/src/chime_voice_host.*`).
Enable it in `~/.config/chime/config.toml`:

```toml
[voice]
enabled = true
linux_hotkey = "right_control"   # left/right/both control|alt|shift; "none" disables
max_record_secs = 600
output_style = "light_clean"
auto_unload_idle = false
```

Hold the hotkey (default Right Ctrl), speak, and release. If the primary selection is non-empty
when recording starts, the transcript is treated as a rewrite instruction for that selected text;
otherwise it is inserted as a transcript. Escape, focus loss, password fields, and taps shorter
than 300 ms commit nothing.

Runtime requirements:

- Audio capture: `parec` (PipeWire/PulseAudio), `arecord` (ALSA), or `pw-record`; or set
  `CHIME_AUDIO_CAPTURE_CMD` to a shell command that writes 16 kHz mono S16LE PCM to stdout.
- Primary selection (rewrite mode): `wl-paste --primary` (Wayland), `xclip`, or `xsel`; or set
  `CHIME_PRIMARY_SELECTION_CMD`.
- Voice model pack in `${XDG_DATA_HOME:-~/.local/share}/chime/models/voice/` with
  `voice_config.json`, `model.safetensors`, `vocab.json`, `merges.txt` (override with
  `CHIME_VOICE_MODEL_DIR`).
- Rewrite model pack in `${XDG_DATA_HOME:-~/.local/share}/chime/models/rewrite/` with
  `config.json`, tokenizer files, and `model.safetensors` (override with
  `CHIME_REWRITE_MODEL_DIR`).

Install all runtime model packs with the helper script, then edit `config.toml` to enable
`[voice]`:

```bash
packaging/linux/install-models.sh                # rerank + voice + rewrite
packaging/linux/install-models.sh --set voice    # one pack: rerank|voice|rewrite
```

The optional GTK4 + libadwaita **Chime Settings** app (`make settings-build`,
`docs/linux-settings.md`) edits `~/.config/chime/config.toml` and downloads/verifies the model
packs (a GUI equivalent of `packaging/linux/install-models.sh`). CPU voice supports live
streaming previews while recording (`[voice] live_preview = true` by default). Fcitx5 wake delivery uses `EventDispatcher` on Fcitx5 `>= 5.1.9`; on older builds
(Ubuntu 24.04 ships 5.1.7) the addon uses a 25 ms main-loop polling fallback only while async
work is active. The portable CPU backend uses runtime-dispatched AVX2/FMA kernels (with a scalar
fallback), rayon row parallelism, and batched prefill/audio decoding; on a Ryzen 7 4800H release
build a ~2 s utterance transcribes in ~1.4–1.6 s and selected-text rewrite takes ~11–13 s end to
end. See [`docs/linux-acceptance.md`](../../docs/linux-acceptance.md) for the real-model
acceptance report, packaging checks, and the manual desktop checklist.

## Verification

- Headless unit tests:
  ```bash
  make fcitx5-test   # Fcitx5 bridge/state tests
  make ibus-test     # IBus keymap/modifier tests
  ```
- Headless end-to-end tests (isolated session bus, config, and data dirs):
  ```bash
  make fcitx5-e2e    # requires fcitx5, dbus-run-session, python3-gi
  make ibus-e2e      # requires ibus, dbus-run-session, python3-gi + IBus typelib
  ```
  Both need `dist/core.imedict` (`make linux-core-dict` or `make build-core-dict`).
- CI: `.github/workflows/ci.yml` runs `linux-fcitx5` (`fcitx5-test`, `fcitx5-e2e`, `linux-deb`)
  and `linux-ibus` (`ibus-test`, `ibus-e2e`, `linux-ibus-deb`).

## Current limitations (tracked in `docs/adr/0001-linux-port-and-compute-backend.md`)

- Linux builds use `chime-ffi --no-default-features --features rewrite-cpu,voice-cpu,neural-cpu`:
  optional pure-Rust CPU neural reranking when a compatible bundle is placed in
  `~/.local/share/chime/neural/` (background async worker with wake/poll delivery; Stage-1
  fallback otherwise), plus the portable CPU rewrite model/worker (`chime-rewrite`), portable CPU
  voice worker + `chime_voice_*` protocol/FFI (`chime-voice-worker` / `chime_voice_worker_main`),
  and shared voice transcript-polish pipeline. CPU voice worker supports live streaming `Partial`
  previews with decoding-time hotword trie logit biasing (no cross-preview preview cache,
  `BI-12L` rescuer, or neural Pass-2). Both frontends wire hold-to-talk dictation and selected-text voice rewrite
  through the shared voice host; install packs with `packaging/linux/install-models.sh` or the
  optional Chime Settings app (`chime-settings`, `docs/linux-settings.md`).
- Fcitx5 and IBus frontends are both native; only one input framework should be active per
  session. `.deb` co-install, installed-package real-model suites, and a GTK3 X11 smoke test are
  verified in [`docs/linux-acceptance.md`](../../docs/linux-acceptance.md); physical GNOME/Wayland
  and Qt/Electron testing is still recommended.
- No custom Chime candidate window on Linux: the host panel renders preedit/candidates; the 5×5
  grid is approximated as five 1×5 rows (one row per page, labels `1`–`5`), with clicks/digits
  mapping to the visible row cell.
- No ghost completion preview: hidden idle `Tab` suggestions are suppressed so `Tab` reaches the
  app.
- `replace_prev_chars` (inline English autocorrect/undo) uses `DeleteSurroundingText` when the
  client advertises SurroundingText, otherwise best-effort forwarded Backspace events.
- Config is hot-reloaded from `~/.config/chime/config.toml`; it can be edited in the optional
  `chime-settings` GTK4/libadwaita window (`docs/linux-settings.md`, covers input/voice/models) or
  manually for the remaining keys.
- See `docs/linux-fcitx5.md` and `docs/linux-ibus.md` for per-host setup, usage, and
  troubleshooting.

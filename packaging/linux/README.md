# Linux packaging and desktop integration

Chime's Linux frontend is a Fcitx5 addon (`libchime-fcitx5.so`) backed by `chime-ffi` built
with `--no-default-features --features neural-cpu` (portable Rust + optional pure-Rust CPU
reranker, no Apple MLX/Metal code). The lexical dictionary `core.imedict` is platform-independent
and is taken from the official release zip.

## What ships

| Path | Purpose |
| --- | --- |
| `/usr/lib/.../fcitx5/libchime-fcitx5.so` | Fcitx5 addon shared library |
| `/usr/share/fcitx5/addon/chime.conf` | Fcitx5 addon registration |
| `/usr/share/fcitx5/inputmethod/chime.conf` | Fcitx5 input method metadata ("Chime 拼音") |
| `/usr/share/chime/core.imedict` | Full offline Chinese lexicon |
| `/usr/share/doc/chime-fcitx5/` | Docs, license, example `environment.d` file |

## Install options

1. **Manual install from source**
   ```bash
   make linux-core-dict     # downloads core.imedict from the matching release zip
   make fcitx5-build
   sudo make fcitx5-install # FCITX5_PREFIX defaults to /usr
   systemctl --user restart fcitx5.service
   ```
   To install for the current user only without root:
   ```bash
   make fcitx5-build FCITX5_PREFIX="$HOME/.local"
   make fcitx5-install FCITX5_PREFIX="$HOME/.local"
   ```
   Fcitx5 must then search the user addon dir as well, for example
   `export FCITX_ADDON_DIRS="$HOME/.local/lib/fcitx5:/usr/lib/fcitx5"` (adjust the system path
   for multiarch distros). The addon finds `$HOME/.local/share/chime/core.imedict` via
   `XDG_DATA_HOME` automatically.

2. **AUR (Arch Linux)** — `packaging/aur/PKGBUILD`
   ```bash
   cd packaging/aur
   makepkg -si
   ```
   This is a `-git` package tracking the Linux port branch; the PKGBUILD fetches the full
   `core.imedict` during `prepare()`. Update `_repo`/branch to upstream once merged.

3. **Ubuntu / Debian `.deb`** — `packaging/debian/build-deb.sh`
   ```bash
   packaging/debian/build-deb.sh
   sudo apt install ./dist/packages/chime-fcitx5_*_amd64.deb
   ```
   Depends on `fcitx5 (>= 5.1.7)`, `fcitx5-chinese-addons`, and recommends a GTK/Qt frontend.
   Includes `core.imedict`. Build the `.deb` on the target distribution (or in a container for
   it) so the addon links against that release's Fcitx5 ABI; Ubuntu 24.04 ships Fcitx5 5.1.7.

4. **Desktop session environment** — `packaging/linux/90-fcitx5-chime.conf`
   Copy to `/etc/environment.d/` or `~/.config/environment.d/`, then log out/in:
   ```
   XMODIFIERS=@im=fcitx
   GTK_IM_MODULE=fcitx
   QT_IM_MODULE=fcitx
   SDL_IM_MODULE=fcitx
   ```
   On Wayland, compositor text-input support and the GTK/Qt Fcitx5 modules should also be
   installed (`fcitx5-frontend-gtk3`, `fcitx5-frontend-gtk4`, `fcitx5-frontend-qt5` on Debian;
   `fcitx5-gtk`, `fcitx5-qt` on Arch).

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

## Verification

- Headless unit/bridge tests: `make fcitx5-test`
- Headless Fcitx5 D-Bus end-to-end test (isolated session bus, config, and data dirs):
  ```bash
  make linux-core-dict   # if dist/core.imedict is missing
  make fcitx5-e2e
  ```
  `make fcitx5-e2e` runs `linux/fcitx5/tests/run_fcitx_e2e.sh` under `dbus-run-session`; it
  needs `fcitx5`, `dbus-run-session`, and `python3-gi`. It covers pinyin preedit/candidates,
  Space/digit selection, 5-row grid paging/Up/Right/click selection, Shift-tap inline English
  autocorrect + undo, `Ctrl+.` punctuation toggle, password-field suppression, and the
  non-SurroundingText `ForwardKey` fallback.
- End-to-end automation is wired into `.github/workflows/ci.yml` (`linux-fcitx5` job).

## Current limitations (tracked in `docs/adr/0001-linux-port-and-compute-backend.md`)

- Linux build uses `chime-ffi --no-default-features --features neural-cpu`: optional pure-Rust
  CPU neural reranking when a compatible bundle is placed in `~/.local/share/chime/neural/`
  (background async worker with wake/poll delivery on Fcitx5 >= 5.1.9; Stage-1 fallback
  otherwise); voice input and AI rewrite are not available.
- Only the Fcitx5 host is implemented (no IBus engine yet).

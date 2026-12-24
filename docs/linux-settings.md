# Chime Settings for Linux (GTK4 + libadwaita)

`chime-settings` is the native Linux configuration window for the portable Chime engine. It
reads and writes the same `~/.config/chime/config.toml` (or `$XDG_CONFIG_HOME/chime/config.toml`)
as the Fcitx5 and IBus frontends, and manages the optional offline model packs under
`${XDG_DATA_HOME:-~/.local/share}/chime/`.

Both input-method frontends poll the config file's mtime on key events and call
`reloadAssets()`, so saving in the settings window takes effect on the next keystroke without
restarting Fcitx5/IBus (the voice host re-reads `[voice]` on the next dictation start).

## What it edits

- **语言 / Language** — the whole window is available in Simplified Chinese and English. The
  **Interface language** dropdown on the first page offers *Follow system* (resolved from
  `LANGUAGE` / `LC_ALL` / `LC_MESSAGES` / `LANG`, Chinese for `zh*`, English otherwise),
  *简体中文*, and *English*. Switching rebuilds the window immediately and persists the choice
  in `$XDG_CONFIG_HOME/chime/ui.json` (`{"language":"auto"|"zh_CN"|"en"}`), separate from
  `config.toml`.
- **通用 (General)** — Pinyin scheme (Full / Xiaohe / Ziranma / Microsoft Shuangpin), Pangu
  spacing, Chinese punctuation, candidate page size (3–9), Chinese/English toggle key, variant
  normalization, CPU neural reranking, Emoji/Kaomoji suggestions, training-sample recording.
- **语音 (Voice)** — `[voice]`: master switch, Linux hotkey (`right_control` default, left/right/both
  control|alt|shift, or disabled), trigger mode (`hold` / `hybrid` / `toggle`), live streaming
  preview, max recording seconds (10–1800), output style (`light_clean` / `written_polish` /
  `raw`), context biasing, clipboard fallback, debug trace recording, custom filler words,
  idle auto-unload and timeout minutes (1–1440).
- **模型 (Models)** — status of the three optional packs and background download + SHA-256
  verification + install (`unzip`):
  - `neural/` — CPU neural reranker (`v0.30.0` zip)
  - `models/voice/` — Qwen3-ASR 0.6B voice pack (`v0.23.0` zip)
  - `models/rewrite/` — rewrite LoRA (`v0.40.0` zip) + `Qwen3-1.7B-4bit` base files from Hugging
    Face (`config.json`, `model.safetensors`, tokenizer files)

  Downloads honor `network_proxy` from `config.toml` (otherwise libsoup uses the environment's
  `HTTP(S)_PROXY`). This is the GUI equivalent of `packaging/linux/install-models.sh`.

The config JSON round-trip and model-pack status logic are covered by `chime-settings-test`
(`make settings-test`). Press **保存** (or `Ctrl+S`) to write `config.toml`; closing without saving
discards UI edits.

## Build and install

Dependencies (Arch): `gtk4 libadwaita libsoup3` + `cmake pkgconf` + Rust toolchain.
Dependencies (Ubuntu 24.04): `libgtk-4-dev libadwaita-1-dev libsoup-3.0-dev cmake g++ pkg-config`.

```bash
make settings-build          # builds chime-ffi (portable) + chime-settings
make settings-test           # unit checks for JSON dump + pack detection + SHA-256
sudo make settings-install   # installs /usr/bin/chime-settings + desktop entry + icon
chime-settings               # or launch "Chime Settings" from the app launcher
```

The app links against the portable `libchime_ffi.a` only for `chime_config_load_default_json` /
`chime_config_save_default_json`; it does not construct an engine or load models, so it starts in
well under a second.

## Packaging

- Debian/Ubuntu: `packaging/debian/build-settings-deb.sh` (or `make linux-settings-deb`) builds
  `dist/packages/chime-settings_<version>_<arch>.deb` depending on `libgtk-4-1`,
  `libadwaita-1-0`, `libsoup-3.0-0`, `unzip`.
- Arch AUR: `packaging/aur/settings/PKGBUILD` (`chime-settings-git`).

## Notes and limitations

- The config window exposes the same core keys as the macOS SwiftUI settings for input, voice,
  and model installation, not every macOS-only visual setting (candidate theme/material, Tier-2
  MLX Qwen3 options, neural ghost completion, nightly evolution controls) — those remain
  macOS-only or can still be edited in `config.toml` directly.
- Candidate layout/theme keys in `config.toml` are preserved on save (the settings app edits
  only the fields it shows and writes the full JSON document back).
- `config.toml` is written atomically by the Rust `ChimeConfig::save` (normalized/clamped), not
  by the C++ app directly.

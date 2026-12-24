# Linux Real-Model Acceptance (P0)

This page records the real-model, headless desktop acceptance pass performed on the Linux port and
documents how to repeat it. The deterministic fake-worker suites (`make fcitx5-e2e` / `make ibus-e2e`)
remain the fast regression tests; this suite replaces the fake workers, fake audio, and tiny
dictionary with the real CPU inference models and the full `core.imedict`.

## Tested host

- CPU: AMD Ryzen 7 4800H (8 cores / 16 threads), 14 GiB RAM + 14 GiB swap
- GPU: NVIDIA GTX 1650 4 GiB (not used; the Linux port runs the pure-Rust CPU backend)
- OS: Omarchy / Arch Linux, Wayland + Hyprland
- Frontends: Fcitx5 (isolated headless session) and IBus 1.5.29 (isolated headless session)
- Speech input: synthetic Mandarin speech (Piper `zh_CN-huayan-medium`) replayed as 16 kHz S16LE
  PCM through `CHIME_AUDIO_CAPTURE_CMD`, because the machine has no human speaker at the keyboard.

## Installed models

Installed with `packaging/linux/install-models.sh`, under
`${XDG_DATA_HOME:-~/.local/share}/chime/`:

| Bundle | Source | Installed size |
| --- | --- | --- |
| Text reranker | `chime-base-model-v0.30.0.zip` (`neural/`) | ~150 MB |
| Standard voice ASR | `chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip` | ~486 MB |
| Rewrite base | `mlx-community/Qwen3-1.7B-4bit` from Hugging Face | ~956 MB |
| Rewrite LoRA | `chime-rewrite-lora-qwen3-1.7b-r16-v16.zip` | 16.6 MB |

```bash
# One-time install (all packs) or select a subset with --set rerank|voice|rewrite
packaging/linux/install-models.sh --set all
```

The official Chime release archives are SHA-256 verified by the script. The rewrite base model is
the public `Qwen3-1.7B-4bit` MLX checkpoint; the rewrite LoRA is applied on top by the CPU
generator.

## Generating speech fixtures

Any 16 kHz mono S16LE PCM clip of ~2 seconds works. Example with Piper and ffmpeg:

```bash
cd /tmp/chime-tts
curl -fLO https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx
curl -fLO https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx.json
echo '今天下午三点开会。' | uv run --with piper-tts piper -m zh_CN-huayan-medium.onnx -f short.wav
ffmpeg -y -i short.wav -ac 1 -ar 16000 -f s16le short.pcm
echo '把这句话改得更正式一点。' | uv run --with piper-tts piper -m zh_CN-huayan-medium.onnx -f rewrite_cmd.wav
ffmpeg -y -i rewrite_cmd.wav -ac 1 -ar 16000 -f s16le rewrite_cmd.pcm
```

## Running the real-model suite

The suite starts an isolated Fcitx5 or IBus session, points it at the real model directories, full
dictionary, and real worker binaries, and checks:

1. Full-dictionary Pinyin preedit/candidates/commit.
2. Real CPU reranker loading and asynchronous UI refresh (Fcitx5 and IBus).
3. Real CPU voice dictation cold + warm (hold-to-talk, status UI, transcript correctness).
4. Real ASR instruction + real rewrite worker on the primary selection.
5. Escape cancellation while recording.

```bash
export CHIME_REAL_DICTATE_PCM=/tmp/chime-tts/short.pcm
export CHIME_REAL_REWRITE_PCM=/tmp/chime-tts/rewrite_cmd.pcm

# Fcitx5 (isolated session; uses linux/fcitx5/build/libchime-fcitx5.so)
dbus-run-session -- linux/acceptance/run_real_model_e2e.sh fcitx5

# IBus (uses linux/ibus/build/chime-ibus-engine; IBUS_ROOT is optional if system IBus exists)
IBUS_ROOT=/tmp/ibus-root dbus-run-session -- linux/acceptance/run_real_model_e2e.sh ibus
```

Model locations default to `~/.local/share/chime/{neural,models/voice,models/rewrite}` and can be
overridden with `CHIME_REAL_NEURAL_DIR`, `CHIME_REAL_VOICE_DIR`, and `CHIME_REAL_REWRITE_DIR`.
Worker binaries default to `target/release/chime-{voice,rewrite}-worker` and can be overridden with
`CHIME_VOICE_WORKER` / `CHIME_REWRITE_WORKER`.

## Results (2026-12-24, Ryzen 7 4800H)

### Reranker

- `cargo run --release -p chime-compute-cpu --example bench_rerank -- ~/.local/share/chime/neural 3`:
  - load `498 ms`
  - cold first batch `649 ms`
  - warm same-prefix median `231 ms`
  - changed-prefix median `455 ms`
- `chime-core` with the real bundle: `status.neural_loaded = true`, async rerank delivered through
  the wake callback/poll path after `~0.44 s` for a 17-key input.
- Fcitx5 and IBus headless sessions both observed the asynchronous UI refresh signal after typing
  `jintiantianqi` with the real bundle loaded.

### Voice dictation

- 1.99 s Mandarin clip -> `今天下午三点开会。` (exact match, deterministic polish) on both Fcitx5
  and IBus.
- Release -> commit latency: `11.8–13.0 s` on both frontends; cold and warm are nearly identical on
  CPU (cold model load ~2.6 s; warm worker stays resident but decode dominates).
- Direct worker probe with a 4.31 s clip: `19.9 s` decode (`~4.6×` slower than real time).
- Status preedit/aux (`语音录音中…`, etc.) appeared in the Fcitx5 client-side UI; Escape cancelled
  without commit in both frontends.

### Rewrite

- Worker model load: `6.1–6.7 s`.
- Generation (`Qwen3-1.7B-4bit` + rewrite LoRA): `48–56 s` for 16–18 output tokens, with TTFT
  `42–48 s` (the long ChatML prompt is prefilled token by token on one CPU thread).
- End-to-end hotkey release -> commit:
  - Fcitx5: `65–86 s` across runs (ASR instruction + cold rewrite load + generation).
  - IBus: `65–71 s`.
- Sample result: draft `这个方案我觉得不太行，帮我改得更正式一点。` -> `这个方案我暂时认为不够成熟，建议我们进行更深入的评估和调整。`
  (greedy/sampling variation across runs is expected).
- Rewrite result was committed after the progress UI, and cancellation worked.

### Frontend checks

- Fcitx5 real-model acceptance: **17/17 checks passed**.
- IBus real-model acceptance: **14/14 checks passed**.
- Wayland primary selection (`wl-copy --primary` / `wl-paste --primary`) round-trip worked on the
  host.
- PipeWire audio capture (`parec --format=s16le --rate=16000 --channels=1 --latency-msec=20`)
  produced a valid 16 kHz mono stream (silence without a human speaker).

### Ubuntu 24.04 / Fcitx5 5.1.7 compatibility (2026-12-24)

- Built the addon against stock Ubuntu 24.04 `fcitx5` 5.1.7 in a clean container, using the
  main-loop polling fallback for builds without `EventDispatcher`.
- Headless fake-worker Fcitx5 suite: **35/35 checks passed**.
- Headless real-model Fcitx5 suite: **17/17 checks passed** (rerank async UI update, dictation,
  rewrite, Escape cancel). Dictation commit latency was `13.84 s` cold / `12.99 s` warm and
  selected-text rewrite took `67.64 s` on the single-threaded CPU backend.

## Portable CPU performance optimization (2026-12-24)

The pre-optimization measurements above were taken with the original single-threaded, scalar
portable CPU backend. The backend now uses runtime-dispatched x86-64 AVX2/FMA kernels with a
portable scalar fallback, rayon row-level parallelism, chunked batched prefill, batched audio
encoder/ASR decoder frames, and mmap + parallel 4/8-bit weight unpacking on model load.

Measurements on a Ryzen 7 4800H (16 logical CPUs, release build), noting noticeable run-to-run
variance on this laptop:

| Path | Before | After |
| --- | --- | --- |
| Rewrite prefill, 128 tokens (`bench_generate`) | ~10.95 s (`~86 ms/token`) | ~3.2–3.3 s (`~25 ms/token`) |
| Rewrite decode | ~96.8 ms/token | ~89 ms/token |
| Rewrite worker model load | ~6.1–6.7 s | ~2.6–2.7 s |
| Rewrite worker generation, 16 tokens | `48–56 s` (TTFT `42–48 s`) | ~5.1–5.2 s (TTFT `3.5–3.8 s`) |
| Rewrite end-to-end, Fcitx5 real model | `65–86 s` | `~11–13 s` |
| Voice dictation, 1.99 s clip | `~12–13 s` | `~1.4–1.6 s` |
| Rerank `bench_rerank` warm same prefix | `~234 ms` | `~66–67 ms` |
| Rerank `bench_rerank` changed prefix | `~470 ms` | `~135–147 ms` |

Post-optimization real-model acceptance: Fcitx5 **17/17 checks passed** (dictation `1.42–1.58 s`,
rewrite `11.20–13.30 s` across runs) and IBus **14/14 checks passed**. Results are still
greedy/sampling-dependent where noted; this optimization improves latency without changing the
portable CPU capability boundary (models can be installed with `packaging/linux/install-models.sh` or the optional GTK4 `chime-settings` app, see [`linux-settings.md`](linux-settings.md)).

### CPU rewrite prefix KV cache (2026-12-24)

`CpuQwen3Generator` and the CPU rewrite model now reuse the longest matching prompt KV prefix
across resident-worker requests (`prefill_reusing_prefix`, used by streaming rewrite, greedy
repair/polish, and the selection-intent gate) and save the new prompt's KV state afterward.
`warmup_voice_polish_prefix` pre-warms only the small, prompt-invariant ChatML header
(`<|im_start|>system ... <|im_start|>user`); pre-warming the long voice-polish instruction on CPU
was deliberately avoided because it added ~20 s to worker startup.

Resident `chime-rewrite-worker` measurements on the reference Ryzen 7 4800H (same instruction,
three sequential rewrites; first request includes the one-time header warmup after `Ready`):

| Resident worker metric | Before prefix cache | With prefix cache |
| --- | --- | --- |
| Rewrite request total | ~4.8–5.7 s | 2.3–2.9 s (first request 3.4 s generation + ~2.6 s warmup) |
| TTFT | ~3.4–4.0 s | 0.8–1.2 s after the first request (first request 2.0 s) |

A fresh real-model Fcitx5 acceptance run after this change passed **17/17** (dictation `1.41 s`
cold / `1.34 s` warm, cold rewrite E2E `13.60 s`, which still includes worker load and first
prefix warmup). Unit tests verify cached prefixes match fresh full prefill within `1e-5`.

### Fcitx5 < 5.1.11 status feedback (2026-12-24)

On Fcitx5 5.1.7/5.1.9 the addon now shows the actual `toast_override` text (for example
`Teh → The`, `已撤回 → teh`, or voice model/worker errors) in the input panel's aux-up row with a
1.6 s autocorrect / 3 s error auto-hide timer, matching the IBus frontend's aux-text behavior,
instead of showing only generic input-method info or occupying the client preedit. Fcitx5
`>= 5.1.11` keeps the native `showCustomInputMethodInformation` toast. Both the Fcitx5 5.1.7
(Ubuntu 24.04 container) and 5.1.25 (host) addon builds compile successfully.

### Actionable first-run failure messages (2026-12-24)

Voice/rewrite preflight errors now name the missing file(s) and the exact remedy instead of only
printing a directory path: missing or incomplete voice packs point to
`packaging/linux/install-models.sh --set voice` / `CHIME_VOICE_MODEL_DIR`; missing or incomplete
rewrite packs point to `--set rewrite` / `CHIME_REWRITE_MODEL_DIR`; missing rewrite worker,
capture tool, and empty-microphone errors now include reinstall/environment/input-device hints.
`docs/linux-fcitx5.md` and `docs/linux-ibus.md` troubleshooting sections document the same
checks.

### Fcitx5 5.1.7 aux-up toast runtime verification (2026-12-24)

Verified in the clean Ubuntu 24.04 container against the installed Fcitx5 5.1.7 addon and the
real Fcitx5 5.1.7 daemon over the portal InputContext D-Bus API: typing `Teh` + Space in inline
English mode produced the aux-up text `Teh → The` with an empty preedit, and the aux-up row
cleared after the 1.6 s auto-hide timer (`aux after space: 'Teh → The'`, `aux after hide: ''`).

## Packaging and installed-package validation (2026-12-24)

The `.deb` packages were built and tested in a clean `ubuntu:24.04` container (the package
target; Fcitx5 5.1.7, IBus 1.5.29, CMake 3.28, GCC 13, Rust 1.100) using the repository's
`packaging/debian/build-deb.sh` and `packaging/debian/build-ibus-deb.sh` scripts. Both packages
build as `chime-fcitx5_0.43.1-1_amd64.deb` and `chime-ibus_0.43.1-1_amd64.deb`.

### Co-install conflict fixed

Both packages previously shipped `/usr/share/chime/core.imedict`, so installing both together
would conflict on the shared file. The IBus package now installs its lexicon and default resource
directory at `/usr/share/ibus/chime/core.imedict`; Fcitx5 keeps `/usr/share/chime/core.imedict`.
The packages now have no overlapping files and install together in one `apt-get install` command:

```bash
sudo apt-get install -y ./dist/packages/chime-fcitx5_*.deb ./dist/packages/chime-ibus_*.deb
```

### Validation performed on the installed packages

- Installed file layout, permissions, metadata, and `chime.xml` absolute engine path checked with
  `dpkg -L` / `dpkg -s`; no file-overlap between the two packages.
- Headless fake-worker suites run against the installed `/usr` addon/engine and installed worker
  paths (no build-tree addon):
  - Fcitx5: **35/35 checks passed**.
  - IBus: **41/41 checks passed**.
- Real-model suites run against the installed `/usr` addon/engine, installed worker binaries, and
  `/usr/share/.../core.imedict`:
  - Fcitx5: **17/17 checks passed**; dictation `1.54 s` cold / `1.73 s` warm; rewrite `12.43 s`.
  - IBus: **14/14 checks passed**; dictation `1.33 s` cold / `1.41 s` warm; rewrite `12.57 s`.
- Real GTK3 application smoke test (Gtk.Entry in a real GTK window under Xvfb/X11 + openbox,
  driven by `xdotool`; not the synthetic D-Bus input context):
  - Installed Fcitx5 addon: typing `nihao` + Space committed `你好`; holding Right Ctrl with
    replayed PCM committed `今天下午三点开会。`; with a primary selection, the same hold-to-talk
    rewrite committed `这个方案我暂时认为不够成熟，建议我们进行更深入的评估和调整。`
  - Installed IBus engine: typing `nihao` + Space committed `你好`.
- Both `.deb` scripts and the installed-package smoke path are now exercised in
  `.github/workflows/ci.yml` (each frontend installs its `.deb` and runs the fake suite against
  the installed addon/engine; a third job co-installs both packages). The same commands were
  replicated manually in the Ubuntu 24.04 container above.

### Re-validation after KV prefix cache and feedback changes (2026-12-24)

After the prefix KV cache (`6cbc8d2`), Fcitx5 pre-5.1.11 aux toast (`e83a280`), actionable failure
messages (`93bedef`), and fake fixture fix (`ad25a1c`), both `.deb` packages were rebuilt and
reinstalled together in the Ubuntu 24.04 container. Re-run on the installed packages:

- Fake-worker suites: Fcitx5 **35/35**, IBus **41/41**.
- Real-model suites: Fcitx5 **17/17** (dictation `1.72 s` cold / `1.74 s` warm, rewrite
  `21.21 s` under container load), IBus **14/14** (dictation `1.66 s` cold / `1.57 s` warm,
  rewrite `20.05 s` under container load).
- Real GTK3 window smoke: Fcitx5 Pinyin `你好`, and Fcitx5 dictation `今天下午三点开会。` plus
  rewrite `这个方案我暂时认为不够成熟，建议我们进行更深入的评估和调整。`; IBus Pinyin `你好`.
- Fcitx5 5.1.7 aux-up toast runtime check passed (see above).

## Arch Linux / AUR packaging validation (2026-12-24)

Built `packaging/aur/PKGBUILD` as an unprivileged `builder` user in a clean
`archlinux:latest` container (`makepkg -s --noconfirm --needed`) against the
`feat/linux-port` branch. Found and fixed a real packaging failure: Arch's global
`-flto=auto` left the bundled SQLite C object's `sqlite3_*` symbols unresolved when linking
`libchime_ffi.a` into the addon/test binaries; the PKGBUILD now sets `options=('!lto')`.

- `makepkg` produced `chime-fcitx5-git 0.43.1.r0.ge2b820e-1` (plus debug package) and `pacman -U`
  installed cleanly.
- Installed layout verified: `/usr/lib/fcitx5/libchime-fcitx5.so`,
  `/usr/lib/fcitx5/chime/{chime-voice-worker,chime-rewrite-worker}`,
  `/usr/share/chime/core.imedict`, `/usr/share/fcitx5/addon/chime.conf`,
  `/usr/share/fcitx5/inputmethod/chime.conf`; `ldd` shows no missing libraries.
- Installed-package headless Fcitx5 E2E in the Arch container: **35/35 checks passed**.

## Live streaming voice preview validation (2026-12-24)

Portable CPU voice now emits `WorkerMsg::Partial` previews while recording: the worker runs a
cooperative-cancellable preview thread over the growing PCM window (`PreviewCancel` generation
token), and the Linux voice host streams captured PCM incrementally and maps preview text to the
preedit (Fcitx5 `Preview` event -> `showVoiceStatus`; IBus `Preview` event -> `showVoiceStatus`).

- Direct worker protocol check (real 1.99 s voice clip streamed in 0.25 s chunks): `loading` ->
  `ready` at 1.03 s, `partial: 今天下午。` at 1.85 s before key-up, `final: 今天下午三点开会。`
  at 3.18 s after `Flush`.
- Real-model headless acceptance now asserts the live preview during the warm dictation:
  Fcitx5 **18/18** (dictation `1.96 s` cold / `1.63 s` warm, rewrite `17.19 s`) and IBus
  **15/15** (dictation `1.41 s` cold / `1.34 s` warm, rewrite `16.25 s`) in the Ubuntu 24.04
  container on `feat/linux-port`.
- Headless fake-worker suites remain Fcitx5 35/35 and IBus 41/41; `ibus-test` and `fcitx5-test`
  bridge unit tests pass.

## Findings and follow-ups

1. **CPU voice/rewrite latency is materially reduced, but remains heavier than Apple Silicon MLX.**
   - On the reference Ryzen 7 4800H, dictation is now ~1.5 s, resident-worker rewrite generation
     is ~2.3–2.9 s per request with prefix KV reuse, and cold rewrite E2E is ~11–14 s (dominated by
     model load and first prefix prefill). Further gains would need faster batched GEMM/weight
     layouts (or escalating to an external optimized kernel backend), and/or smaller/quantized
     rewrite models. Low-core-count hosts without AVX2/FMA fall back to portable scalar kernels and
     will be slower.

2. **Installed-package automation is covered; physical Wayland desktop and real-microphone
   checks remain manual.**
   - Automated verification now covers clean Ubuntu 24.04 package build, co-install, installed
     addon/engine fake and real-model suites, and a GTK3 application on X11 (Xvfb).
   - Still to check on physical desktops: GNOME/KDE Wayland with Fcitx5 and IBus, Qt/Electron and
     terminal apps, real PipeWire/ALSA microphone capture, desktop shortcut conflicts, and
     long-session memory/CPU behavior.

3. **Model installation is scripted** (`packaging/linux/install-models.sh`) or available from the
   optional GTK4 `chime-settings` app (`docs/linux-settings.md`), which edits input/voice config
   and downloads + SHA-256-verifies the three model packs. Rewrite requires the ~956 MB
   `Qwen3-1.7B-4bit` Hugging Face base model plus the 16.6 MB LoRA.

4. **Known CPU voice limitations remain**: live streaming `Partial` previews are implemented
   (background preview thread with cooperative cancellation), but there is no cross-preview
   acoustic cache, no `BI-12L` rescuer, and no neural Pass-2 delivery.

## Manual desktop checklist (remaining physical-desktop checks)

- [x] Build both `.deb` packages on Ubuntu 24.04, co-install them, and verify installed files and
      `chime.xml` engine path (clean container).
- [x] Installed addon/engine fake and real-model headless acceptance (Fcitx5 35/35 + 18/18, IBus
      41/41 + 15/15).
- [x] Real GTK3 entry smoke test under X11 (Xvfb): Fcitx5 Pinyin, dictation, and rewrite; IBus
      Pinyin.
- [x] Fcitx5 5.1.7 aux-up autocorrect toast displays and auto-hides in a real Fcitx5 daemon.
- [ ] Install on a physical desktop, restart Fcitx5/IBus, confirm Chime selected.
- [ ] Confirm real `core.imedict` candidate quality and paging in a focused app on Wayland.
- [ ] Reranker enabled: candidate ordering changes asynchronously for a longer input.
- [ ] Voice dictation with a real microphone (PipeWire/Pulse and ALSA fallback), holding 2–3 s,
      status preedit visible, final text committed at cursor.
- [ ] Voice rewrite with real primary selection in a browser, editor, and terminal; verify
      replacement and `CHIME_PRIMARY_SELECTION_CMD` fallback for apps without a selection.
- [ ] Cancel with Escape, switch focus mid-recording, and enter a password field (secure input).
- [ ] Failure cases: missing microphone, missing/invalid model pack, worker exit/timeout, hotkey
      conflict with desktop shortcuts.
- [ ] Check Qt/Electron/terminal apps, Wayland vs X11, and memory/CPU during a longer session.

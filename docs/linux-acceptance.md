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

## Findings and follow-ups

1. **Performance is the current blocker for usable voice/rewrite parity.**
   - A 2 s utterance waits ~12 s; selected-text rewrite waits ~65–86 s.
   - Root causes: the pure-Rust CPU backend is single-threaded; quantized GEMV/dequantization is
     scalar; prefill runs one token at a time (a ~100+ token rewrite prompt costs tens of seconds
     before the first output token). Voice ASR has the same single-thread per-token cost plus the
     audio encoder.
   - Follow-up options: multithreaded GEMV across rows, batched prefill, SIMD/weight repacking
     (portable intrinsics or an external optimized GEMM backend), and/or smaller/quantized rewrite
     models. Until then, document these latencies clearly and consider disabling voice/rewrite CPU
     paths by default on slower machines.

2. **Interactive real-desktop verification still needs a rebuilt/installed system package.**
   - On this host the running desktop Fcitx5 uses an older installed
     `/usr/lib/fcitx5/libchime-fcitx5.so` that predates the voice host wiring; the automated
     real-model suite therefore ran isolated sessions against the build-tree addon and worker
     binaries.
   - Next: install the newly built `.deb` / AUR package and manually test GTK, Qt, Electron, and
     terminal apps on Wayland and X11 with a real microphone.

3. **Model installation is now scripted** (`packaging/linux/install-models.sh`), but there is still
   no settings GUI or in-app downloader. Rewrite requires the ~956 MB `Qwen3-1.7B-4bit` Hugging
   Face base model plus the 16.6 MB LoRA.

4. **Known CPU voice limitations remain**: final-only output (no streaming `Partial` preview),
   no `BI-12L` rescuer, no neural Pass-2 delivery.

## Manual desktop checklist (still required)

- [ ] Install new package, restart Fcitx5/IBus, confirm Chime selected.
- [ ] Confirm real `core.imedict` candidate quality and paging in a focused app.
- [ ] Reranker enabled: candidate ordering changes asynchronously for a longer input.
- [ ] Voice dictation with a real microphone (PipeWire/Pulse and ALSA fallback), holding 2–3 s,
      status preedit visible, final text committed at cursor.
- [ ] Voice rewrite with real primary selection in a browser, editor, and terminal; verify
      replacement and `CHIME_PRIMARY_SELECTION_CMD` fallback for apps without a selection.
- [ ] Cancel with Escape, switch focus mid-recording, and enter a password field (secure input).
- [ ] Failure cases: missing microphone, missing/invalid model pack, worker exit/timeout, hotkey
      conflict with desktop shortcuts.
- [ ] Repeat on both Fcitx5 and IBus, on Wayland and X11, and check memory/CPU during a session.

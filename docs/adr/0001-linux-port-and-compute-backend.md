# ADR-0001: Linux Support Plan and Cross-Platform Compute Strategy

- **Status**: Accepted (implemented; physical-desktop verification remains manual)
- **Date**: 2026-12-23
- **Deciders**: Chime maintainers
- **Supersedes**: None
- **Related**: `crates/metal`, `crates/neural`, `crates/voice`, `crates/rewrite`, `crates/ffi`, `macos/`

---

## 1. Context

Chime is currently a macOS 14+ (Apple Silicon) input method. The repository is a Rust workspace with a
Swift 6 InputMethodKit host:

- **Portable already**: `chime-phonetics`, `chime-lexicon`, `chime-decoder`, `chime-core` (with
  `--no-default-features`), and `chime-ffi` (with `--no-default-features`) are plain Rust and compile on
  Linux today.
- **Apple-coupled**:
  1. **Host layer**: `macos/` is a Swift 6 `InputMethodKit` app and cannot be reused on Linux.
  2. **Inference backend**: `crates/metal` depends on `objc2`, `objc2-foundation`, `objc2-metal`,
     `dispatch2`, and its `build.rs` invokes `xcrun metal` to AOT-compile
     `shaders/chime_metal31.metal`.
  3. **Unconditional dependency edges**: `chime-neural`, `chime-voice`, `chime-rewrite` and
     `apps/cli` unconditionally depend on `chime-metal`, so the workspace cannot build as a whole on
     Linux.
  4. **OS-specific behavior inside `chime-core`**: config/data paths under
     `~/Library/Application Support/Chime` (`crates/core/src/config.rs`, `crates/core/src/evolution.rs`),
     `IsSecureEventInputEnabled()` usage (`crates/core/src/key.rs:68`), macOS bundle IDs, and live
     context extraction in Swift.

Verified on Arch Linux (2026-12-23):

```text
cargo check -p chime-core --no-default-features --lib   # 0 errors, 48 crates
cargo check -p chime-ffi  --no-default-features --lib   # 0 errors
```

This confirms the product core is already portable; the work is to decouple build-time platform
dependencies, add a Linux input-method host, and later supply non-Metal inference backends.

### Goals

1. A user on Arch Linux / Ubuntu can install and use Chime as a Pinyin IME (initially Stage-1,
   deterministic/lattice decoding).
2. The workspace builds and tests cleanly on Linux CI without Apple SDKs, while macOS builds and
   behavior remain unchanged.
3. Neural reranking, voice, and rewrite capabilities can be re-introduced on Linux through an explicit
   backend boundary without redesigning the higher layers twice.
4. Keep the existing macOS product quality and performance intact (no regressions).

### Non-goals (for the first milestone)

- Parity of every macOS-only UX feature (Liquid Glass, SwiftUI settings window, auto-update, notarized
  `.pkg`, Apple-specific IMK workarounds).
- Nightly personalization / Metal-only LoRA training on Linux.
- Supporting non-Apple GPU or CPU backends in the first deliverable.
- Replacing the macOS host or rewriting `crates/decoder` / `crates/core` architecture.

---

## 2. Decisions

### D1. Phased delivery, host-first, backend-later

Deliver value in this order so there is a usable product early:

1. **Phase 0** — Workspace portability and dependency decoupling (this ADR's immediate target).
2. **Phase 1** — Extract platform-neutral pure-Rust model assets (`chime-tensor`).
3. **Phase 2** — Platform paths, secure-input and host-identity abstractions in `chime-core`.
4. **Phase 3** — Linux IME host: **Fcitx5 first**, then IBus.
5. **Phase 4** — Compute backend trait and a CPU reference backend spike.
6. **Phase 5** — Port voice/rewrite capabilities (optional, after reranker works).
7. **Phase 6** — Packaging, CI, documentation.

### D2. Do not build a kernel-level `crates/compute` abstraction in Phase 0

A generic buffer/pipeline/shader abstraction would leak Metal-specific concepts (unified memory,
SIMD groups, tiling) or force a lowest-common-denominator API. With only one backend, the trait shape
would be speculative. Instead:

- In Phase 0, only **cfg-gate Metal dependencies** and **extract pure-Rust assets**.
- Define backend traits at the **model capability level** (e.g. rerank scoring, beam decode, ASR
  transcribe) only after a second backend (CPU spike or `candle` prototype) reveals the real needs.
- Existing seam to build on: `NeuralReranker` trait in `crates/decoder/src/lib.rs:125`.

### D3. Linux input method host: Fcitx5 first, IBus second

- **Fcitx5** is the primary target (Arch, KDE, many Wayland/X11 setups). The addon can call the
  existing JSON-over-C ABI in `crates/ffi` (`chime_engine_new`, `chime_session_create`,
  `chime_process_key`, `chime_candidates_slice`, `chime_select_candidate`,
  `chime_commit_composition`, etc.). Candidate UI and key capture are handled by Fcitx5 itself.
- **IBus** is the secondary target to cover stock Ubuntu/GNOME via a D-Bus engine.
- No new custom candidate-panel rendering is required for the first milestone.

### D4. Linux platform conventions

- Paths move to XDG base directories (`XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`), while
  keeping `chime_engine_new_with_dirs` for explicit host overrides.
- Host application identity on Linux uses Fcitx5 `program` / X11 `WM_CLASS` in place of macOS bundle
  IDs.
- Secure-input detection has no direct Linux equivalent; use Fcitx5 client state / password hint
  mechanisms where available and degrade safely.

### D5. Branch, commit, and verification workflow

- All work happens on a feature/refactor branch, never on `main`:
  - `feat/linux-port` (or `refactor/<scope>` for pure refactors).
- Each phase is self-contained and must pass its verification commands before committing.
- Commit messages must be English and follow Conventional Commits:
  `<type>(<scope>): <subject>` (types: `feat`, `fix`, `refactor`, `docs`, `test`, `build`, `ci`,
  `chore`).
- Never commit untracked scratch files (`.codegraph/`, local build artifacts, private model data).
- Do not edit macOS code paths without verifying the macOS build/check where feasible.

---

## 3. Phase Plan

Each phase lists: scope, concrete tasks, affected paths, verification, and suggested commit(s).

### Phase 0 — Workspace portability and dependency decoupling

**Goal**: `cargo check` for the portable workspace subset succeeds on Linux; Metal crates are only
compiled on macOS; existing macOS builds unchanged.

Tasks:

1. **Target-gate Metal dependencies**
   - In `crates/neural/Cargo.toml`, `crates/voice/Cargo.toml`, `crates/rewrite/Cargo.toml`:
     make `chime-metal` a macOS-only dependency (or gate behind a feature that is unavailable on
     non-macOS).
   - Add non-macOS stub modules/types so these crates can still compile on Linux when their
     features are off (e.g. return a clear "Metal backend unavailable on this platform" error).
   - Rename/alias the legacy `neural-mlx` / `voice-mlx` / `rewrite-mlx` features where needed (they
     actually gate the Metal backend). Keep backward-compatible aliases if external scripts use them.
2. **Gate `crates/metal` build**
   - `crates/metal/build.rs`: skip `xcrun` invocation on non-macOS targets and emit a clear cfg/error.
   - Ensure `crates/metal` itself is excluded or stubbed on non-macOS so `cargo check --workspace`
     never tries to compile `objc2*`.
3. **Feature-gate CLI subcommands**
   - `apps/cli/Cargo.toml`: make neural/voice/rewrite dependencies optional and default them off on
     non-macOS (or behind a `neural-metal` feature).
   - `apps/cli/src/main.rs`: compile-gate neural/voice/rewrite commands; keep `decode`,
     `dict-build-base`, `dict-compile`, `pack`, `eval` (non-neural paths) working on Linux.
4. **Workspace defaults and CI**
   - Adjust `[workspace] default-members` or default features so a plain `cargo check` on Linux
     succeeds.
   - Add a Linux CI job (or Makefile target) running the portable test suite.

Affected paths:

- `Cargo.toml`
- `crates/metal/Cargo.toml`, `crates/metal/build.rs`
- `crates/neural/Cargo.toml`, `crates/neural/src/lib.rs` (and stub module)
- `crates/voice/Cargo.toml`, `crates/voice/src/lib.rs`
- `crates/rewrite/Cargo.toml`, `crates/rewrite/src/lib.rs`
- `crates/core/Cargo.toml` / `crates/ffi/Cargo.toml` (feature naming/aliases)
- `apps/cli/Cargo.toml`, `apps/cli/src/main.rs`
- `Makefile`, `.github/workflows/*` (if present)

Verification:

```bash
# Linux
cargo check --workspace
cargo test -p chime-phonetics -p chime-lexicon -p chime-decoder -p chime-core --no-default-features --lib
cargo test -p chime-ffi --no-default-features --lib
cargo run -p chime-cli -- decode "nihao"

# macOS (must remain unchanged)
cargo check --workspace
cargo test --workspace --lib
```

Acceptance criteria:

- Linux: workspace checks cleanly without Apple SDK; portable crates' tests pass; `chime decode`
  works.
- macOS: existing default build and tests pass unchanged (Metal path still active by default).
- No public FFI signature removals; no behavior changes on macOS.

Suggested commit:

```text
refactor(build): gate Metal backend dependencies to macOS and keep workspace portable on Linux
```

---

### Phase 1 — Extract platform-neutral pure-Rust assets into `chime-tensor`

**Goal**: Tokenizer, weight metadata/loading primitives, and shared error/config types no longer live
inside the Apple-only `crates/metal`.

Scope:

- Move pure-Rust code out of `crates/metal`:
  - `bpe.rs` (`ByteLevelBpe`, byte encoder, Qwen3 pretokenization)
  - `MetalQuantConfig`, `MetalModelConfig` (rename to platform-neutral names, keep type aliases in
    `chime-metal` for compatibility)
  - safetensors parsing/validation helpers that do not touch Metal buffers
  - shared error/config structs needed by higher crates
- Keep GPU buffer/upload/arena logic in `crates/metal`.

Affected paths: `crates/tensor/*` (new), `crates/metal/*`, `crates/neural/src/*`,
`crates/voice/src/*`, `crates/rewrite/src/*`.

Verification:

```bash
cargo test -p chime-tensor
cargo check --workspace           # macOS
cargo check --workspace           # Linux
```

Acceptance criteria:

- `neural` / `voice` / `rewrite` no longer depend on `crates/metal` for tokenizer/config/metadata
  types.
- Cross-backend numeric/model loading contracts documented in `chime-tensor`.
- Existing tests pass unchanged.

Suggested commits:

```text
refactor(tensor): extract platform-neutral tokenizer and model config from chime-metal
refactor(neural,voice,rewrite): consume chime-tensor types
```

---

### Phase 2 — Core portability abstractions

**Goal**: Remove macOS assumptions from `chime-core`.

Tasks:

1. **Paths**: introduce a `ChimePaths` / platform dirs resolver with XDG fallbacks on Linux and
   `~/Library/Application Support/Chime` on macOS. Migrate hardcoded paths in `config.rs` and
   `evolution.rs`.
2. **Secure input**: abstract `is_secure_input()` behind a platform function/trait; macOS keeps
   `IsSecureEventInputEnabled`; Linux returns a host-supplied flag (from Fcitx5 client state).
3. **Host identity**: document and normalize `app_bundle_id` to a platform-agnostic
   `host_app_id` (bundle ID on macOS, program name/WM_CLASS on Linux) while preserving wire format.
4. **Socket paths** for `rewrite-worker` under XDG runtime dir on Linux.
5. Keep `chime_engine_new_with_dirs` as the host injection point.

Verification:

```bash
cargo test -p chime-core --lib
cargo test -p chime-core --lib --no-default-features
# macOS workspace tests
```

Suggested commit:

```text
refactor(core): abstract platform paths, secure input, and host identity for Linux portability
```

---

### Phase 3 — Linux IME host (Fcitx5 first, IBus second)

**Goal**: usable Linux Pinyin IME over the existing C ABI.

Tasks:

1. Create `linux/fcitx5/` (C++ addon or Rust crate with thin C++ binding):
   - engine lifecycle maps to `ChimeEngine` + sessions;
   - key events → `chime_process_key`; update preedit/candidates via Fcitx5 APIs;
   - candidate selection → `chime_select_candidate` / commit;
   - async rerank wake callback → `chime_poll_async_rerank` (safe no-op when backend offline);
   - context sync → `chime_sync_context_ex` with program name and surrounding text.
2. Build integration: link `chime-ffi` staticlib or produce a shared library; add Makefile targets.
3. Smoke test guide for Arch (`fcitx5` + `fcitx5-chinese-addons` environment) and Ubuntu.
4. Document known limitations (no neural rerank initially, no voice).

Verification:

- Unit/integration tests for the thin bridge where testable without a display server.
- Manual E2E matrix: Fcitx5 on X11 and Wayland; typing Chinese, candidate paging, commit, English
  toggle, punctuation toggle.
- Existing macOS build/tests unaffected.

Suggested commits:

```text
feat(fcitx5): add Linux Fcitx5 input method engine over chime-ffi C ABI
docs(linux): document Arch and Ubuntu installation and smoke-test steps
```

---

### Phase 4 — Compute backend trait and CPU reference backend

**Goal**: define model-level backend abstraction validated by a second implementation.

Tasks:

1. Define trait(s) at the model capability level (not kernel level), e.g. rerank scoring,
   bi-12L beam decode, ASR transcription, rewrite; align with `NeuralReranker`.
2. Implement a CPU reference backend (`chime-compute-cpu` or similar) for the smallest useful unit
   (reranker scoring / small model decode) using the shared `chime-tensor` layouts.
3. Make `chime-neural` generic over the backend (or enum dispatch) with Metal still default on
   macOS.
4. Add golden numeric regression tests comparing Metal vs CPU outputs on fixed fixtures.
5. Only now consider formal crate layout:
   - `crates/compute` = traits + shared types
   - `crates/compute-metal` = existing Metal implementation
   - `crates/compute-cpu` = reference implementation
   - later `compute-vulkan` / `compute-cuda` / `compute-hip`

Verification:

```bash
cargo test -p chime-compute-cpu
cargo test -p chime-neural            # macOS Metal parity + Linux CPU
cargo bench / eval on test_holdout (regression guard)
```

Suggested commit:

```text
refactor(compute): introduce model-level compute backend trait and CPU reference backend
```

---

### Phase 5 — Voice and rewrite on Linux (in progress)

- [x] Portable deterministic `chime-rewrite` / `chime-voice` pipeline modules compile and are
  tested on Linux (`c3ddcbe`).
- [x] Portable pure-Rust Qwen3 causal generator with quantized weights + LoRA in
  `chime-compute-cpu` (`f5c4203`).
- [x] CPU `Qwen3RewriteModel` + worker protocol on Linux, with tiny-model golden `OK!` output
  matching the Metal fixture; FFI features `rewrite-cpu` / `voice-cpu` expose the selection-intent
  classifier, shared voice transcript polishing, and rewrite worker entry point.
- [x] Portable CPU `Qwen3-ASR` acoustic/decoder engine (`CpuQwen3Asr` in `chime-compute-cpu`:
  `AuT` CNN + windowed transformer encoder + Qwen3 decoder + greedy transcription; `Qwen3AsrEngine`
  in `crates/voice/src/model_cpu.rs` integrates Whisper Mel, tokenizer prompts, deliver mode,
  and repetition guards for base packs).
- [x] Linux portable voice worker + FFI protocol path: `worker_cpu.rs` framed `--voice-worker`
  loop, portable `VoiceCoordinator`, `chime_voice_worker_main` / `chime_voice_*` /
  `chime_voice_inprocess_*` under `voice-cpu`, and the `chime-voice-worker` binary. Live
  streaming `Partial` previews on a cancellable background thread plus decoding-time hotword trie
  logit biasing (no cross-preview preview cache, `BI-12L` rescuer, or neural Pass-2 delivery).
- [x] Frontend UI integration for voice dictation and selected-text rewrite via the shared Linux
  voice host in both Fcitx5 and IBus (`chime_voice_host.{hpp,cpp}`), bundled
  `chime-voice-worker` / `chime-rewrite-worker` binaries, configurable `[voice] linux_hotkey`,
  status preedit/toast, primary-selection rewrite, and isolated fake-worker E2E coverage.
- [x] Real-model headless acceptance on the full dictionary and real rerank/voice/rewrite packs:
  Fcitx5 18/18 and IBus 15/15 checks pass (`docs/linux-acceptance.md`, `linux/acceptance/`),
  including async reranker UI refresh, cold/warm dictation, selected-text rewrite, and Escape
  cancellation. After the portable CPU optimization and rewrite prefix KV cache, measured
  latencies on a Ryzen 7 4800H are ~1.4–1.7 s for a 2 s utterance and ~2.3–2.9 s per resident
  rewrite request (cold rewrite E2E ~11–21 s, dominated by model load); see
  `docs/linux-acceptance.md`.
- [x] Clean Ubuntu 24.04 package build/co-install, installed-package fake and real-model suites,
  and a real GTK3 X11 smoke test (Fcitx5 Pinyin/dictation/rewrite, IBus Pinyin) are verified; see
  `docs/linux-acceptance.md`.
- [ ] Physical-desktop validation with real microphone and focused Qt/Electron/terminal apps on
  Wayland and X11 (manual checklist in `docs/linux-acceptance.md`).
- [ ] CPU/streaming voice parity follow-ups (cross-preview preview cache, `BI-12L` rescuer,
  neural Pass-2 delivery); live streaming `Partial` previews, CPU rewrite/voice latency
  optimization, and prefix KV reuse are in place.
- Gate behind feature flags; disable cleanly on unsupported platforms.
- Evaluate using existing `benchmarks/` and `chime replay-gate` where portable.

### Phase 6 — Packaging, CI, docs

- Packaging: AUR `PKGBUILD` (Arch), `.deb` packaging (Ubuntu), install script.
- CI: Linux build/test job; keep macOS job intact.
- Docs: `docs/linux.md` or README section covering install, limitations, roadmap.
- Release notes without overstating parity.

---

## 4. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Phase 0 feature-gating breaks macOS Metal build | High | Keep Metal default on macOS; run `cargo check/test --workspace` on macOS before merge; avoid changing FFI signatures |
| Model-level trait designed before second backend exists | Medium | Delay trait until Phase 4 CPU spike; keep Phase 0 minimal |
| Fcitx5 addon ABI/language complexity | Medium | Prefer C++ addon calling stable C ABI from `chime-ffi`; keep bridge thin; smoke test early |
| Non-Metal inference quality drop | Medium | Ship Stage-1 first; treat neural rerank as enhancement; measure with existing benchmarks |
| Weight format/kwas quantization differences across backends | High | Shared loading contract in `chime-tensor`; golden parity fixtures |
| Wayland/X11 input method differences | Medium | Test both on Arch/Ubuntu; rely on Fcitx5 abstractions |
| Scope creep into all macOS features | Medium | Explicit non-goals and phased milestones |

---

## 5. Open Questions

1. Which Ubuntu/GNOME path is required for the first release: Fcitx5 only, or IBus must ship in the
   same milestone?
2. Should `chime-cli` on Linux include a CPU backend by default, or be Stage-1-only until Phase 4?
3. Which Linux distro packaging is first priority for the fork: AUR or `.deb`?
4. Is upstreaming the Linux port planned, or is this maintained primarily in the fork
   (`YQJWXZ/chime`)? This affects CI hosting and docs tone.

---

## 6. Immediate Next Step

Proceed with **Phase 0** on branch `feat/linux-port` (or a dedicated `refactor/...` branch), commit
after each logical refactor with English Conventional Commit messages, and verify both Linux portable
tests and the macOS build path.

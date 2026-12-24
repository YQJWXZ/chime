#!/usr/bin/env python3
"""Real-model headless acceptance tests for the Chime Fcitx5 and IBus frontends.

Unlike the deterministic fake-worker suites, this script drives the real CPU voice and rewrite
workers and the full offline dictionary in an isolated session. It is launched by
`run_real_model_e2e.sh`; see `linux/acceptance/README.md`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time


def require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"{name} is not set")
    return value


def set_primary_selection(text: str) -> None:
    path = require_env("CHIME_E2E_PRIMARY_FILE")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def select_audio(name: str) -> None:
    src = require_env(name)
    dst = require_env("CHIME_REAL_AUDIO_FILE")
    shutil.copyfile(src, dst)


def run_fcitx5() -> int:
    repo = require_env("CHIME_REPO_ROOT")
    sys.path.insert(0, os.path.join(repo, "linux", "fcitx5", "tests"))
    import fcitx_e2e_test as fx  # type: ignore[import-not-found]

    f = fx
    f.wait_for_fcitx()
    ctx = f.InputContext("firefox")
    checks = 0
    try:
        # 1. Full-dictionary Pinyin with the real CPU neural reranker bundle available.
        ctx.clear()
        handled = ctx.type_text("nihao")
        f.check(handled is True, "real-dict Pinyin letters are handled")
        f.check(f.preedit_text(ctx.last_ui()) == "ni'hao", "real-dict preedit shows ni'hao")
        f.check("你好" in f.candidates(ctx.last_ui()), "real-dict candidates contain 你好")
        checks += 4
        ctx.clear()
        f.check(ctx.key(ord(" ")) is True, "Space commits the highlighted candidate")
        f.check(bool(ctx.signals("CommitString")), "Pinyin Space emits a commit")
        print(f"INFO: real-dict commit={ctx.signals('CommitString')[-1]!r}")
        checks += 2

        # 1b. Real CPU neural reranker: async result wakes Fcitx5 and refreshes the candidate UI.
        ctx.clear()
        ctx.type_text("jintiantianqi")
        before_count = len(ctx.signals("UpdateClientSideUI"))
        before_candidates = f.candidates(ctx.last_ui())
        ctx.pump(1800)
        after_count = len(ctx.signals("UpdateClientSideUI"))
        after_candidates = f.candidates(ctx.last_ui())
        print(
            f"INFO: rerank ui_updates={before_count}->{after_count} "
            f"before={before_candidates[:5]!r} after={after_candidates[:5]!r}"
        )
        f.check(after_count > before_count, "real CPU reranker pushes an async UI update")
        f.check(bool(after_candidates), "reranked candidate list remains populated")
        checks += 2
        ctx.clear()
        ctx.key(f.KEY_ESCAPE, 0, False)
        ctx.pump(80)

        # 2. Hold-to-talk dictation with real CPU ASR (cold load + decode).
        set_primary_selection("")
        select_audio("CHIME_REAL_DICTATE_PCM")
        ctx.clear()
        handled = ctx.key(f.KEY_CONTROL_R, f.STATE_CTRL, False)
        f.check(handled is True, "Right Ctrl press starts real dictation")
        ctx.pump(2400)
        ctx.key(f.KEY_CONTROL_R, 0, True)
        started = time.monotonic()
        committed = f.wait_until(lambda: bool(ctx.signals("CommitString")), timeout=240.0)
        elapsed = time.monotonic() - started
        text = ctx.signals("CommitString")[-1][0] if committed else ""
        print(f"INFO: real dictation cold elapsed={elapsed:.2f}s text={text!r}")
        f.check(committed, "real voice dictation commits within 240s")
        f.check("今天下午三点开会" in text, f"real voice transcript matches ({text!r})")
        f.check(
            any(
                "语音录音中" in f.preedit_text(ui) or "语音录音中" in f.aux_text(ui)
                for ui in ctx.signals("UpdateClientSideUI")
            ),
            "dictation showed recording status in the client UI",
        )
        checks += 4

        # 3. Warm second dictation (resident worker, no model reload).
        set_primary_selection("")
        select_audio("CHIME_REAL_DICTATE_PCM")
        ctx.clear()
        ctx.key(f.KEY_CONTROL_R, f.STATE_CTRL, False)
        saw_preview = False
        for _ in range(40):
            ctx.pump(100)
            for ui in ctx.signals("UpdateClientSideUI"):
                if "今天" in f.preedit_text(ui) or "今天" in f.aux_text(ui):
                    saw_preview = True
                    break
            if saw_preview:
                break
        ctx.key(f.KEY_CONTROL_R, 0, True)
        started = time.monotonic()
        committed = f.wait_until(lambda: bool(ctx.signals("CommitString")), timeout=120.0)
        elapsed = time.monotonic() - started
        text = ctx.signals("CommitString")[-1][0] if committed else ""
        print(f"INFO: real dictation warm elapsed={elapsed:.2f}s text={text!r}")
        f.check(committed and "今天下午三点开会" in text, "warm real dictation commits transcript")
        f.check(saw_preview, "warm real dictation showed a live streaming preview while recording")
        checks += 2

        # 4. Selected-text rewrite: real ASR instruction -> real Qwen3-1.7B + LoRA worker.
        draft = "这个方案我觉得不太行，帮我改得更正式一点。"
        set_primary_selection(draft)
        select_audio("CHIME_REAL_REWRITE_PCM")
        ctx.clear()
        handled = ctx.key(f.KEY_CONTROL_R, f.STATE_CTRL, False)
        f.check(handled is True, "Right Ctrl press starts real rewrite")
        ctx.pump(2500)
        ctx.key(f.KEY_CONTROL_R, 0, True)
        started = time.monotonic()
        committed = f.wait_until(lambda: bool(ctx.signals("CommitString")), timeout=240.0)
        elapsed = time.monotonic() - started
        text = ctx.signals("CommitString")[-1][0] if committed else ""
        print(f"INFO: real rewrite elapsed={elapsed:.2f}s draft={draft!r} result={text!r}")
        f.check(committed, "real rewrite commits within 240s")
        f.check(bool(text.strip()) and text.strip() != draft, "real rewrite produces changed text")
        checks += 2

        # 5. Escape cancellation while recording commits nothing.
        set_primary_selection("")
        select_audio("CHIME_REAL_DICTATE_PCM")
        ctx.clear()
        ctx.key(f.KEY_CONTROL_R, f.STATE_CTRL, False)
        ctx.pump(150)
        f.check(ctx.key(f.KEY_ESCAPE, 0, False) is True, "Escape cancels active real recording")
        ctx.pump(500)
        ctx.key(f.KEY_CONTROL_R, 0, True)
        ctx.pump(300)
        f.check(not ctx.signals("CommitString"), "cancelled real recording commits nothing")
        checks += 2
    finally:
        ctx.close()
    print(f"All Fcitx5 real-model acceptance checks passed ({checks} checks).")
    return 0


def run_ibus() -> int:
    repo = require_env("CHIME_REPO_ROOT")
    sys.path.insert(0, os.path.join(repo, "linux", "ibus", "tests"))
    import ibus_e2e_test as ib  # type: ignore[import-not-found]

    ib.wait_for_ibus()
    client = ib.Client("real-model")
    checks = 0
    try:
        client.clear()
        handled = client.type_text("nihao")
        ib.check(handled is True, "real-dict Pinyin letters are handled")
        ib.check(client.last_preedit() == "ni'hao", "real-dict preedit shows ni'hao")
        ib.check("你好" in client.candidates(), "real-dict candidates contain 你好")
        checks += 3
        client.clear()
        ib.check(client.key(ord(" ")) is True, "Space commits the highlighted candidate")
        ib.check(bool(client.sigs("commit")), "Pinyin Space emits a commit")
        print(f"INFO: real-dict commit={client.sigs('commit')[-1]!r}")
        checks += 2

        client.clear()
        client.type_text("jintiantianqi")
        before_count = len(client.sigs("table"))
        before_candidates = client.candidates()
        ib.pump(1800)
        after_count = len(client.sigs("table"))
        after_candidates = client.candidates()
        print(
            f"INFO: rerank table_updates={before_count}->{after_count} "
            f"before={before_candidates[:5]!r} after={after_candidates[:5]!r}"
        )
        ib.check(after_count > before_count, "real CPU reranker pushes an async IBus update")
        ib.check(bool(after_candidates), "reranked IBus candidate list remains populated")
        checks += 2
        client.clear()
        client.key(ib.KEY_ESCAPE)
        ib.pump(80)

        set_primary_selection("")
        select_audio("CHIME_REAL_DICTATE_PCM")
        client.clear()
        handled = client.key(ib.KEY_CONTROL_R, ib.STATE_CTRL)
        ib.check(handled is True, "Right Ctrl press starts real dictation")
        ib.pump(2400)
        client.key(ib.KEY_CONTROL_R, ib.STATE_RELEASE)
        started = time.monotonic()
        committed = ib.wait_until(lambda: bool(client.sigs("commit")), timeout=240.0)
        elapsed = time.monotonic() - started
        text = client.sigs("commit")[-1][0] if committed else ""
        print(f"INFO: real IBus dictation cold elapsed={elapsed:.2f}s text={text!r}")
        ib.check(committed, "real IBus dictation commits within 240s")
        ib.check("今天下午三点开会" in text, f"real IBus voice transcript matches ({text!r})")
        checks += 2

        set_primary_selection("")
        select_audio("CHIME_REAL_DICTATE_PCM")
        client.clear()
        client.key(ib.KEY_CONTROL_R, ib.STATE_CTRL)
        saw_preview = False
        for _ in range(40):
            ib.pump(100)
            for text, _cursor, visible in client.sigs("preedit"):
                if visible and "今天" in text:
                    saw_preview = True
                    break
            if saw_preview:
                break
        client.key(ib.KEY_CONTROL_R, ib.STATE_RELEASE)
        started = time.monotonic()
        committed = ib.wait_until(lambda: bool(client.sigs("commit")), timeout=120.0)
        elapsed = time.monotonic() - started
        text = client.sigs("commit")[-1][0] if committed else ""
        print(f"INFO: real IBus dictation warm elapsed={elapsed:.2f}s text={text!r}")
        ib.check(committed and "今天下午三点开会" in text, "warm real IBus dictation commits")
        ib.check(saw_preview, "warm real IBus dictation showed a live streaming preview while recording")
        checks += 2

        draft = "这个方案我觉得不太行，帮我改得更正式一点。"
        set_primary_selection(draft)
        select_audio("CHIME_REAL_REWRITE_PCM")
        client.clear()
        handled = client.key(ib.KEY_CONTROL_R, ib.STATE_CTRL)
        ib.check(handled is True, "Right Ctrl press starts real IBus rewrite")
        ib.pump(2500)
        client.key(ib.KEY_CONTROL_R, ib.STATE_RELEASE)
        started = time.monotonic()
        committed = ib.wait_until(lambda: bool(client.sigs("commit")), timeout=240.0)
        elapsed = time.monotonic() - started
        text = client.sigs("commit")[-1][0] if committed else ""
        print(f"INFO: real IBus rewrite elapsed={elapsed:.2f}s draft={draft!r} result={text!r}")
        ib.check(committed, "real IBus rewrite commits within 240s")
        ib.check(bool(text.strip()) and text.strip() != draft, "real IBus rewrite changes text")
        checks += 2

        set_primary_selection("")
        select_audio("CHIME_REAL_DICTATE_PCM")
        client.clear()
        client.key(ib.KEY_CONTROL_R, ib.STATE_CTRL)
        ib.pump(150)
        ib.check(client.key(ib.KEY_ESCAPE) is True, "Escape cancels active real IBus recording")
        ib.pump(500)
        client.key(ib.KEY_CONTROL_R, ib.STATE_RELEASE)
        ib.pump(300)
        ib.check(not client.sigs("commit"), "cancelled real IBus recording commits nothing")
        checks += 2
    finally:
        client.close()
    print(f"All IBus real-model acceptance checks passed ({checks} checks).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", choices=["fcitx5", "ibus"], required=True)
    args = parser.parse_args()
    try:
        if args.frontend == "fcitx5":
            return run_fcitx5()
        return run_ibus()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

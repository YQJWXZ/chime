#!/usr/bin/env python3
"""Headless Fcitx5 end-to-end tests for the Chime addon over the portal InputMethod D-Bus API.

Run via:
    make fcitx5-e2e

The runner (run_fcitx_e2e.sh) starts an isolated Fcitx5 on a private session bus and points
`CHIME_RESOURCES_DIR` at dist/ so the tests use the full dictionary without touching the user's
real config, user store, or running Fcitx5 instance.

Coverage:
  * Pinyin preedit/candidate rendering, Space and digit selection
  * Expanded 5-row grid paging (Down/Up), horizontal highlight (Right), and click selection
  * Shift-tap inline English, autocorrect (`Teh ` -> `The `) + DeleteSurroundingText, Backspace undo
  * `Ctrl + .` punctuation toggle and pass-through when punctuation is off
  * Password / secure input suppression and recovery after leaving the password field
  * Non-SurroundingText fallback via ForwardKey(BackSpace) injections
  * Hold-to-talk voice dictation (right Control) via fake voice worker + fake capture
  * Selected-text voice rewrite via primary-selection capture + fake rewrite worker
"""

from __future__ import annotations

import argparse
import os
import sys
import time

try:
    import gi

    gi.require_version("Gio", "2.0")
    from gi.repository import Gio, GLib
except Exception as exc:  # pragma: no cover - dependency error path
    print(f"ERROR: python3-gi (Gio) is required: {exc}", file=sys.stderr)
    sys.exit(2)

DEST = "org.fcitx.Fcitx5"
PORTAL_IFACE = "org.fcitx.Fcitx.InputMethod1"
PORTAL_PATH = "/org/freedesktop/portal/inputmethod"
CONTEXT_IFACE = "org.fcitx.Fcitx.InputContext1"
CONTROLLER_IFACE = "org.fcitx.Fcitx.Controller1"

# Keep these in sync with fcitx-utils/capabilityflags.h.
CAP_CLIENT_SIDE_UI = 1 << 0
CAP_PREEDIT = 1 << 1
CAP_PASSWORD = 1 << 3
CAP_FORMATTED_PREEDIT = 1 << 4
CAP_SURROUNDING_TEXT = 1 << 6
CAP_CLIENT_SIDE_INPUT_PANEL = 1 << 39
CLIENT_CAPS = (
    CAP_CLIENT_SIDE_UI
    | CAP_PREEDIT
    | CAP_FORMATTED_PREEDIT
    | CAP_SURROUNDING_TEXT
    | CAP_CLIENT_SIDE_INPUT_PANEL
)

# X11 keysyms used by Fcitx5's D-Bus frontend.
KEY_BACKSPACE = 0xFF08
KEY_ESCAPE = 0xFF1B
KEY_LEFT = 0xFF51
KEY_UP = 0xFF52
KEY_RIGHT = 0xFF53
KEY_DOWN = 0xFF54
KEY_SHIFT_L = 0xFFE1
KEY_CONTROL_R = 0xFFE4
STATE_SHIFT = 1 << 0
STATE_CTRL = 1 << 2

BUS = Gio.bus_get_sync(Gio.BusType.SESSION, None)
_checks = 0


def check(condition: bool, message: str) -> None:
    global _checks
    if not condition:
        raise AssertionError(message)
    _checks += 1
    print(f"PASS: {message}")


def call_sync(
    path: str,
    iface: str,
    method: str,
    signature: str | None = None,
    args: tuple | None = None,
):
    params = GLib.Variant(signature, args) if signature else None
    return BUS.call_sync(
        DEST,
        path,
        iface,
        method,
        params,
        None,
        Gio.DBusCallFlags.NONE,
        5_000,
        None,
    )


def wait_for_fcitx(timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            reply = BUS.call_sync(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "NameHasOwner",
                GLib.Variant("(s)", (DEST,)),
                None,
                Gio.DBusCallFlags.NONE,
                1_000,
                None,
            )
            if reply.unpack()[0]:
                return
        except GLib.Error:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"timed out waiting for {DEST} on the private session bus")


class InputContext:
    def __init__(self, program: str = "firefox"):
        self.path = ""
        self.uuid: bytes = b""
        self.events: list[tuple[str, tuple]] = []
        self.subscription = 0
        # Retry until the addon input method is discoverable on a fresh bus.
        for attempt in range(50):
            try:
                reply = call_sync(
                    PORTAL_PATH,
                    PORTAL_IFACE,
                    "CreateInputContext",
                    "(a(ss))",
                    ([("program", program)],),
                )
                self.path, self.uuid = reply.unpack()
                break
            except GLib.Error:
                if attempt == 49:
                    raise
                time.sleep(0.1)
        self.subscription = BUS.signal_subscribe(
            DEST,
            None,
            None,
            self.path,
            None,
            Gio.DBusSignalFlags.NONE,
            self._on_signal,
        )
        self.set_caps(CLIENT_CAPS)
        self.m("FocusIn")
        self._activate_chime()
        self.clear()

    def _on_signal(self, _conn, _sender, _obj, _iface, signal_name, params):
        self.events.append((signal_name, params.unpack()))

    def pump(self, ms: int = 80) -> None:
        deadline = time.monotonic() + ms / 1000.0
        ctx = GLib.MainContext.default()
        while time.monotonic() < deadline:
            while ctx.iteration(False):
                pass
            time.sleep(0.004)

    def m(self, name: str, signature: str | None = None, args: tuple | None = None, wait: int = 70):
        reply = call_sync(self.path, CONTEXT_IFACE, name, signature, args)
        self.pump(wait)
        return reply.unpack()

    def _activate_chime(self) -> None:
        for _ in range(40):
            call_sync(
                "/controller",
                CONTROLLER_IFACE,
                "SetCurrentIM",
                "(s)",
                ("chime",),
            )
            self.pump(60)
            if any(
                signal == "CurrentIM" and values[1] == "chime"
                for signal, values in self.events
            ):
                return
        raise RuntimeError("Chime input method did not become current")

    def set_caps(self, caps: int) -> None:
        self.m("SetSupportedCapability", "(t)", (0xFFFFFFFFFFFFFFFF,))
        self.m("SetCapability", "(t)", (caps,))

    def clear(self) -> None:
        self.events.clear()

    def key(self, keyval: int, state: int = 0, release: bool = False, keycode: int = 0) -> bool:
        reply = call_sync(
            self.path,
            CONTEXT_IFACE,
            "ProcessKeyEvent",
            "(uuubu)",
            (keyval, keycode, state, release, 0),
        )
        self.pump(50)
        return bool(reply.unpack()[0])

    def type_text(self, text: str) -> bool:
        handled = False
        for ch in text:
            handled = self.key(ord(ch))
        self.pump(60)
        return handled

    def tap_shift(self) -> None:
        self.key(KEY_SHIFT_L, STATE_SHIFT, False)
        self.key(KEY_SHIFT_L, 0, True)
        self.pump(80)

    def signals(self, name: str) -> list[tuple]:
        return [values for signal, values in self.events if signal == name]

    def last_ui(self):
        uis = self.signals("UpdateClientSideUI")
        return uis[-1] if uis else None

    def close(self) -> None:
        if self.subscription:
            BUS.signal_unsubscribe(self.subscription)
            self.subscription = 0
        if self.path:
            try:
                call_sync(self.path, CONTEXT_IFACE, "DestroyIC")
            except GLib.Error:
                pass
            self.path = ""


def candidates(ui) -> list[str]:
    return [text for _label, text in ui[4]] if ui else []


def aux_text(ui) -> str:
    return "".join(text for text, _attr in ui[2]) if ui else ""


def preedit_text(ui) -> str:
    return "".join(text for text, _attr in ui[0]) if ui else ""


def wait_until(predicate, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    context = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while context.iteration(False):
            pass
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def set_primary_selection(text: str) -> None:
    path = os.environ.get("CHIME_E2E_PRIMARY_FILE")
    if not path:
        raise RuntimeError("CHIME_E2E_PRIMARY_FILE is not set")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def test_voice() -> None:
    ctx = InputContext("firefox")
    try:
        # Hold-to-talk dictation: fake capture -> fake voice worker -> CommitString.
        set_primary_selection("")
        ctx.clear()
        handled = ctx.key(KEY_CONTROL_R, STATE_CTRL, False)
        check(handled is True, "Right Ctrl press starts voice dictation")
        ctx.pump(350)
        handled = ctx.key(KEY_CONTROL_R, 0, True)
        check(handled is True, "Right Ctrl release stops voice recording")
        committed = wait_until(lambda: bool(ctx.signals("CommitString")))
        check(
            committed and ctx.signals("CommitString")[-1] == ("你好世界",),
            "hold-to-talk dictation commits the voice transcript",
        )

        # Selected text + spoken instruction routes through the rewrite worker.
        set_primary_selection("草稿文本")
        ctx.clear()
        handled = ctx.key(KEY_CONTROL_R, STATE_CTRL, False)
        check(handled is True, "Right Ctrl press starts voice rewrite")
        ctx.pump(350)
        ctx.key(KEY_CONTROL_R, 0, True)
        committed = wait_until(lambda: bool(ctx.signals("CommitString")))
        check(
            committed and ctx.signals("CommitString")[-1] == ("改写:草稿文本->你好世界",),
            "voice rewrite commits the rewritten selection",
        )

        # Escape cancels an in-flight recording without committing anything.
        set_primary_selection("")
        ctx.clear()
        ctx.key(KEY_CONTROL_R, STATE_CTRL, False)
        ctx.pump(150)
        handled = ctx.key(KEY_ESCAPE, 0, False)
        check(handled is True, "Escape cancels active voice recording")
        ctx.pump(500)
        ctx.key(KEY_CONTROL_R, 0, True)
        ctx.pump(200)
        check(not ctx.signals("CommitString"), "cancelled voice recording commits nothing")
    finally:
        ctx.close()


def run_tests() -> None:
    wait_for_fcitx()
    ctx = InputContext("firefox")
    try:
        # 1. Pinyin preedit + candidates + Space commit.
        ctx.clear()
        handled = ctx.type_text("nihao")
        ui = ctx.last_ui()
        check(handled is True, "Pinyin letters are handled by Chime")
        check(preedit_text(ui) == "ni'hao", "preedit shows segmented ni'hao")
        check("你好" in candidates(ui), "candidate list contains 你好")
        ctx.clear()
        handled = ctx.key(ord(" "))
        check(handled is True, "Space commits the highlighted candidate")
        check(ctx.signals("CommitString")[-1] == ("你好",), "Space commits 你好")

        # 2. Digit selection.
        ctx.clear()
        ctx.type_text("nihao")
        ctx.clear()
        ctx.key(ord("1"))
        check(ctx.signals("CommitString")[-1] == ("你好",), "Digit 1 commits 你好")

        # 3. Expanded grid: Down opens grid, further Down pages rows, Up returns, Right moves
        #    highlight, and SelectCandidate uses the current grid page mapping.
        ctx.clear()
        ctx.type_text("shijie")
        page0 = candidates(ctx.last_ui())
        check(bool(page0) and page0[0] == "世界", "initial page starts with 世界")

        ctx.clear()
        handled = ctx.key(KEY_DOWN)
        check(handled is True, "first Down opens the expanded grid")
        check(candidates(ctx.last_ui()) == page0, "opening the grid keeps the first row visible")

        ctx.clear()
        handled = ctx.key(KEY_DOWN)
        page1 = candidates(ctx.last_ui())
        check(handled is True and bool(page1) and page1[0] != page0[0], "second Down pages to row 2")

        ctx.clear()
        handled = ctx.key(KEY_DOWN)
        page2 = candidates(ctx.last_ui())
        check(handled is True and bool(page2) and page2[0] != page1[0], "third Down pages to row 3")

        ctx.clear()
        handled = ctx.key(KEY_UP)
        check(handled is True and candidates(ctx.last_ui()) == page1, "Up returns to the previous grid row")

        ctx.clear()
        handled = ctx.key(KEY_RIGHT)
        ui = ctx.last_ui()
        check(handled is True and ui is not None and ui[5] == 1, "Right moves highlight horizontally")

        ctx.clear()
        ctx.m("SelectCandidate", "(i)", (0,), wait=120)
        check(
            ctx.signals("CommitString")[-1] == (page1[0],),
            "SelectCandidate commits the first item of the visible grid row",
        )

        # 4. Shift-tap inline English + autocorrect + Backspace undo (SurroundingText path).
        ctx.clear()
        ctx.tap_shift()
        ui = ctx.last_ui()
        check("英" in aux_text(ui), "Shift tap enters inline English mode (拼 (英))")

        ctx.clear()
        for ch in "Teh":
            ctx.key(ord(ch))
        ctx.clear()
        ctx.key(ord(" "))
        commits = ctx.signals("CommitString")
        deletes = ctx.signals("DeleteSurroundingText")
        check(bool(commits) and commits[-1] == ("The ",), "autocorrect commits 'The '")
        check(bool(deletes) and deletes[-1] == (-3, 3), "autocorrect deletes the 3 mistyped chars")

        ctx.clear()
        ctx.key(KEY_BACKSPACE)
        commits = ctx.signals("CommitString")
        deletes = ctx.signals("DeleteSurroundingText")
        check(bool(commits) and commits[-1] == ("Teh",), "immediate Backspace restores 'Teh'")
        check(bool(deletes) and deletes[-1] == (-4, 4), "undo deletes the 4 corrected chars")

        ctx.clear()
        ctx.tap_shift()
        check("中" in aux_text(ctx.last_ui()), "Shift tap returns to Chinese mode (拼 (中))")

        # 5. Punctuation + Ctrl + . toggle.
        ctx.clear()
        ctx.key(ord("."))
        check(ctx.signals("CommitString")[-1] == ("。",), "period commits full-width 。")

        ctx.clear()
        handled = ctx.key(ord("."), STATE_CTRL)
        check(handled is True, "Ctrl + . is handled")

        ctx.clear()
        handled = ctx.key(ord("."))
        check(handled is False and not ctx.signals("CommitString"), "punctuation off passes ASCII . through")
        ctx.key(ord("."), STATE_CTRL)

        # 6. Password field: no candidates/commit, then recover on normal field.
        ctx.clear()
        ctx.set_caps(CLIENT_CAPS | CAP_PASSWORD)
        ctx.pump(80)
        ctx.type_text("nihao")
        ui = ctx.last_ui()
        check(ui is None or candidates(ui) == [], "password field hides candidates")
        check(not ctx.signals("CommitString"), "password field does not commit")

        ctx.clear()
        ctx.set_caps(CLIENT_CAPS)
        ctx.pump(80)
        ctx.type_text("nihao")
        ui = ctx.last_ui()
        check(ui is not None and "你好" in candidates(ui), "normal input recovers after leaving password field")
        ctx.key(KEY_ESCAPE)
    finally:
        ctx.close()

    # 7. Clients without SurroundingText: fallback via ForwardKey(BackSpace) + CommitString.
    ctx = InputContext("firefox")
    try:
        ctx.set_caps(CLIENT_CAPS & ~CAP_SURROUNDING_TEXT)
        ctx.pump(100)
        ctx.clear()
        ctx.tap_shift()
        ctx.clear()
        for ch in "Teh":
            ctx.key(ord(ch))
        ctx.clear()
        ctx.key(ord(" "))
        commits = ctx.signals("CommitString")
        forwarded = ctx.signals("ForwardKey")
        backspaces = [event for event in forwarded if event[0] == KEY_BACKSPACE]
        check(bool(commits) and commits[-1] == ("The ",), "fallback autocorrect commits 'The '")
        check(len(backspaces) >= 6, "fallback forwards three Backspace press/release pairs")
    finally:
        ctx.close()

    test_voice()
    print(f"All Fcitx5 end-to-end tests passed ({_checks} checks).")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-fcitx", action="store_true")
    parser.add_argument("--log", default="")
    args = parser.parse_args()
    try:
        if args.wait_fcitx:
            wait_for_fcitx()
        run_tests()
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

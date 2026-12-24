#!/usr/bin/env python3
"""Headless IBus end-to-end tests for Chime.

Run via:
    make ibus-e2e

The launcher starts an isolated ibus-daemon on a private session bus and points
`CHIME_RESOURCES_DIR` at dist/ so the tests use the full dictionary without touching the user's
real config, user store, or running IBus instance.

Coverage:
  * Pinyin preedit/candidates rendering, Space and digit selection
  * Expanded 5-row grid paging (Down/Up), horizontal highlight (Right), digit selection
  * Shift-tap inline English, autocorrect (`Teh ` -> `The `) + delete-surrounding-text,
    Backspace undo, and status toast (拼 (英) / 拼 (中))
  * `Ctrl + .` punctuation toggle and pass-through when punctuation is off
  * Password / secure input suppression and recovery after leaving the password field
  * Non-SurroundingText fallback via ForwardKey(BackSpace) injections
  * Hold-to-talk voice dictation (right Control) via fake voice worker + fake capture
  * Selected-text voice rewrite via primary-selection capture + fake rewrite worker
"""

from __future__ import annotations

import os
import sys
import time

try:
    import gi

    gi.require_version("IBus", "1.0")
    from gi.repository import GLib, IBus
except Exception as exc:  # pragma: no cover - dependency error path
    print(f"ERROR: python3-gi with IBus typelib is required: {exc}", file=sys.stderr)
    sys.exit(2)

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
STATE_RELEASE = 1 << 30  # IBUS_RELEASE_MASK

CLIENT_CAPS = (
    IBus.Capabilite.PREEDIT_TEXT
    | IBus.Capabilite.LOOKUP_TABLE
    | IBus.Capabilite.FOCUS
    | IBus.Capabilite.AUXILIARY_TEXT
    | IBus.Capabilite.SURROUNDING_TEXT
)

_checks = 0


def check(condition: bool, message: str) -> None:
    global _checks
    if not condition:
        raise AssertionError(message)
    _checks += 1
    print(f"PASS: {message}", flush=True)


def pump(ms: int = 80) -> None:
    deadline = time.monotonic() + ms / 1000.0
    context = GLib.MainContext.default()
    while time.monotonic() < deadline:
        while context.iteration(False):
            pass
        time.sleep(0.004)


class Client:
    """Thin IBus client used as a fake application + panel."""

    def __init__(self, tag: str, caps: int = CLIENT_CAPS):
        self.tag = tag
        self.bus = IBus.Bus()
        if not self.bus.is_connected():
            raise RuntimeError("IBus bus is not connected")
        if not self.bus.set_global_engine("chime"):
            raise RuntimeError("failed to set global IBus engine to chime")
        self.ctx = self.bus.create_input_context(f"chime-e2e-{tag}")
        self.events: list[tuple[str, tuple]] = []
        self.ctx.set_capabilities(caps)
        self.ctx.connect("commit-text", self._on_commit)
        self.ctx.connect("update-preedit-text", self._on_preedit)
        self.ctx.connect("update-lookup-table", self._on_table)
        self.ctx.connect("hide-preedit-text", lambda _c: self._record("hide-preedit", ()))
        self.ctx.connect("hide-lookup-table", lambda _c: self._record("hide-table", ()))
        self.ctx.connect("update-auxiliary-text", self._on_aux)
        self.ctx.connect("hide-auxiliary-text", lambda _c: self._record("hide-aux", ()))
        self.ctx.connect("forward-key-event", self._on_forward)
        self.ctx.connect("delete-surrounding-text", self._on_delete)
        self.ctx.focus_in()
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            engine = self.ctx.get_engine()
            if engine is not None and engine.get_name() == "chime":
                break
            pump(40)
        engine = self.ctx.get_engine()
        if engine is None or engine.get_name() != "chime":
            raise RuntimeError("Chime engine did not activate on the IBus input context")
        pump(350)
        self.clear()

    def _record(self, kind: str, args: tuple) -> None:
        self.events.append((kind, args))

    def _on_commit(self, _c, text) -> None:
        self._record("commit", (text.text,))

    def _on_preedit(self, _c, text, cursor_pos, visible) -> None:
        self._record("preedit", (text.text, cursor_pos, visible))

    def _on_table(self, _c, table, visible) -> None:
        candidates = []
        labels = []
        for i in range(table.get_number_of_candidates()):
            cand = table.get_candidate(i)
            label = table.get_label(i)
            candidates.append(cand.text if cand is not None else None)
            labels.append(label.text if label is not None else None)
        self._record(
            "table",
            (candidates, labels, table.get_cursor_pos(), table.get_orientation(), visible),
        )

    def _on_aux(self, _c, text, visible) -> None:
        self._record("aux", (text.text, visible))

    def _on_forward(self, _c, keyval, keycode, state) -> None:
        self._record("forward", (keyval, keycode, state))

    def _on_delete(self, _c, offset, nchars) -> None:
        self._record("delete", (offset, nchars))

    def clear(self) -> None:
        self.events.clear()

    def sigs(self, kind: str) -> list[tuple]:
        return [args for name, args in self.events if name == kind]

    def key(self, keyval: int, state: int = 0, keycode: int = 0) -> bool:
        handled = bool(self.ctx.process_key_event(keyval, keycode, state))
        pump(55)
        return handled

    def type_text(self, text: str) -> bool:
        handled = False
        for ch in text:
            handled = self.key(ord(ch))
        pump(60)
        return handled

    def tap_shift(self) -> None:
        self.key(KEY_SHIFT_L, STATE_SHIFT)
        self.key(KEY_SHIFT_L, STATE_RELEASE)
        pump(90)

    def last_preedit(self) -> str | None:
        value = None
        visible = False
        for name, args in self.events:
            if name == "preedit":
                value, _cursor, visible = args
            elif name == "hide-preedit":
                value, visible = None, False
        return value if visible else None

    def last_table(self):
        """Returns (candidates, labels, cursor_pos, orientation) for the latest visible table."""
        table = None
        visible = False
        for name, args in self.events:
            if name == "table":
                table, visible = args, bool(args[4])
                if not visible:
                    table = None
            elif name == "hide-table":
                table, visible = None, False
        return table if visible else None

    def candidates(self) -> list[str]:
        table = self.last_table()
        return list(table[0]) if table else []

    def last_aux(self) -> str:
        text = ""
        for name, args in self.events:
            if name == "aux":
                value, visible = args
                text = value if visible else ""
            elif name == "hide-aux":
                text = ""
        return text

    def close(self) -> None:
        try:
            self.ctx.focus_out()
            pump(40)
            self.ctx.destroy()
        except Exception:
            pass
        try:
            self.bus.destroy()
        except Exception:
            pass


def wait_for_ibus(timeout: float = 15.0) -> IBus.Bus:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            bus = IBus.Bus()
            if bus.is_connected():
                return bus
        except Exception as exc:  # pragma: no cover - startup retry
            last_error = exc
        pump(100)
    raise RuntimeError(f"timed out waiting for ibus-daemon: {last_error}")


def test_pinyin_and_selection(client: Client) -> None:
    client.clear()
    handled = client.type_text("nihao")
    check(handled is True, "Pinyin letters are handled by Chime")
    check(client.last_preedit() == "ni'hao", "preedit shows segmented ni'hao")
    check("你好" in client.candidates(), "candidate list contains 你好")

    client.clear()
    handled = client.key(ord(" "))
    check(handled is True, "Space commits the highlighted candidate")
    check(client.sigs("commit")[-1] == ("你好",), "Space commits 你好")

    client.clear()
    client.type_text("nihao")
    client.clear()
    client.key(ord("1"))
    check(client.sigs("commit")[-1] == ("你好",), "Digit 1 commits 你好")


def test_grid(client: Client) -> None:
    client.clear()
    client.type_text("shijie")
    page0 = client.candidates()
    check(bool(page0) and page0[0] == "世界", "initial page starts with 世界")
    check(len(page0) == 5, "normal candidate page shows 5 candidates")
    table = client.last_table()
    check(table is not None and table[2] == 0, "initial highlight is candidate 1")

    client.clear()
    handled = client.key(KEY_DOWN)
    check(handled is True, "first Down opens the expanded grid")
    check(client.candidates() == page0, "opening the grid keeps the first row visible")
    table = client.last_table()
    check(table is not None and table[1] == ["1", "2", "3", "4", "5"],
          "grid rows are labelled 1-5")

    client.clear()
    handled = client.key(KEY_DOWN)
    page1 = client.candidates()
    check(handled is True and bool(page1) and page1[0] != page0[0], "second Down pages to row 2")

    client.clear()
    handled = client.key(KEY_DOWN)
    page2 = client.candidates()
    check(handled is True and bool(page2) and page2[0] != page1[0], "third Down pages to row 3")

    client.clear()
    handled = client.key(KEY_UP)
    check(handled is True and client.candidates() == page1, "Up returns to the previous grid row")

    client.clear()
    handled = client.key(KEY_RIGHT)
    table = client.last_table()
    check(handled is True and table is not None and table[2] == 1,
          "Right moves highlight horizontally")

    # In grid mode, digit 1 commits the first candidate of the highlighted row.
    client.clear()
    handled = client.key(ord("1"))
    check(handled is True and client.sigs("commit")[-1] == (page1[0],),
          "grid digit 1 commits the first item of the visible row")

    client.clear()
    client.key(KEY_ESCAPE)
    pump(50)
    check(client.last_table() is None, "Escape closes the grid/candidate UI")


def test_english_autocorrect(client: Client) -> None:
    client.clear()
    client.tap_shift()
    check("英" in client.last_aux(), "Shift tap enters inline English mode (拼 (英))")

    client.clear()
    client.type_text("Teh")
    client.clear()
    handled = client.key(ord(" "))
    commits = client.sigs("commit")
    deletes = client.sigs("delete")
    check(handled is True and bool(commits) and commits[-1] == ("The ",),
          "autocorrect commits 'The '")
    check(bool(deletes) and deletes[-1] == (-3, 3),
          "autocorrect deletes the 3 mistyped chars via DeleteSurroundingText")
    check("The" in client.last_aux() or "Teh" in client.last_aux(),
          "autocorrect shows a status toast")

    client.clear()
    handled = client.key(KEY_BACKSPACE)
    commits = client.sigs("commit")
    deletes = client.sigs("delete")
    check(handled is True and bool(commits) and commits[-1] == ("Teh",),
          "immediate Backspace restores 'Teh'")
    check(bool(deletes) and deletes[-1] == (-4, 4),
          "undo deletes the 4 corrected chars")

    client.clear()
    client.tap_shift()
    check("中" in client.last_aux(), "Shift tap returns to Chinese mode (拼 (中))")


def test_punctuation(client: Client) -> None:
    client.clear()
    handled = client.key(ord("."))
    check(handled is True and client.sigs("commit")[-1] == ("。",),
          "period commits full-width 。")

    client.clear()
    handled = client.key(ord("."), STATE_CTRL)
    check(handled is True, "Ctrl + . is handled")

    client.clear()
    handled = client.key(ord("."))
    check(handled is False and not client.sigs("commit"),
          "punctuation off passes ASCII . through")

    client.clear()
    handled = client.key(ord("."), STATE_CTRL)
    check(handled is True, "Ctrl + . restores Chinese punctuation")


def test_secure_input(client: Client) -> None:
    client.clear()
    client.ctx.set_content_type(int(IBus.InputPurpose.PASSWORD), 0)
    pump(100)
    client.type_text("nihao")
    check(not client.sigs("commit") and not client.candidates() and client.last_preedit() is None,
          "password field suppresses candidates, preedit, and commits")

    client.clear()
    client.ctx.set_content_type(int(IBus.InputPurpose.FREE_FORM), 0)
    pump(100)
    client.type_text("nihao")
    check(client.last_preedit() == "ni'hao" and "你好" in client.candidates(),
          "normal input recovers after leaving password field")
    client.key(KEY_ESCAPE)
    pump(50)


def test_fallback_without_surrounding(caps: int = CLIENT_CAPS) -> None:
    client = Client("fallback", caps & ~IBus.Capabilite.SURROUNDING_TEXT)
    try:
        client.clear()
        client.tap_shift()
        client.clear()
        client.type_text("Teh")
        client.clear()
        client.key(ord(" "))
        commits = client.sigs("commit")
        forwarded = client.sigs("forward")
        backspaces = [ev for ev in forwarded if ev[0] == KEY_BACKSPACE]
        check(bool(commits) and commits[-1] == ("The ",),
              "fallback autocorrect commits 'The '")
        check(len(backspaces) >= 6,
              "fallback forwards three Backspace press/release pairs")
        check(not client.sigs("delete"), "fallback path does not emit DeleteSurroundingText")
    finally:
        client.close()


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


def test_voice(client: Client) -> None:
    set_primary_selection("")
    client.clear()
    handled = client.key(KEY_CONTROL_R, STATE_CTRL)
    check(handled is True, "Right Ctrl press starts voice dictation")
    pump(350)
    handled = client.key(KEY_CONTROL_R, STATE_RELEASE)
    check(handled is True, "Right Ctrl release stops voice recording")
    committed = wait_until(lambda: bool(client.sigs("commit")))
    check(
        committed and client.sigs("commit")[-1] == ("你好世界",),
        "hold-to-talk dictation commits the voice transcript",
    )

    set_primary_selection("草稿文本")
    client.clear()
    handled = client.key(KEY_CONTROL_R, STATE_CTRL)
    check(handled is True, "Right Ctrl press starts voice rewrite")
    pump(350)
    client.key(KEY_CONTROL_R, STATE_RELEASE)
    committed = wait_until(lambda: bool(client.sigs("commit")))
    check(
        committed and client.sigs("commit")[-1] == ("改写:草稿文本->你好世界",),
        "voice rewrite commits the rewritten selection",
    )

    set_primary_selection("")
    client.clear()
    client.key(KEY_CONTROL_R, STATE_CTRL)
    pump(150)
    handled = client.key(KEY_ESCAPE)
    check(handled is True, "Escape cancels active voice recording")
    pump(500)
    client.key(KEY_CONTROL_R, STATE_RELEASE)
    pump(200)
    check(not client.sigs("commit"), "cancelled voice recording commits nothing")


def run_tests() -> None:
    wait_for_ibus()
    client = Client("main")
    try:
        test_pinyin_and_selection(client)
        test_grid(client)
        test_english_autocorrect(client)
        test_punctuation(client)
        test_secure_input(client)
        test_voice(client)
    finally:
        client.close()
    test_fallback_without_surrounding()
    print(f"All IBus end-to-end tests passed ({_checks} checks).")


def main() -> int:
    try:
        run_tests()
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

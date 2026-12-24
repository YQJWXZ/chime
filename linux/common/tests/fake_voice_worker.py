#!/usr/bin/env python3
"""Fake Chime --voice-worker used by the Linux input-method end-to-end tests.

Speaks the real length-prefixed framed protocol (tag 1 JSON control / tag 2 f32 PCM) but
returns a fixed transcript after Flush so tests do not need a real model pack.
"""

import json
import struct
import sys


def read_exact(n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = sys.stdin.buffer.read(n - len(data))
        if not chunk:
            return b""
        data += chunk
    return data


def write_json(payload: dict) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sys.stdout.buffer.write(b"\x01" + struct.pack("<I", len(body)) + body)
    sys.stdout.buffer.flush()


def main() -> int:
    session_id = 0
    while True:
        tag = read_exact(1)
        if not tag:
            return 0
        raw_len = read_exact(4)
        if not raw_len:
            return 0
        (length,) = struct.unpack("<I", raw_len)
        payload = read_exact(length)
        if len(payload) != length:
            return 0
        if tag != b"\x01":
            continue
        try:
            msg = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 1
        msg_type = msg.get("type")
        if msg_type == "init":
            session_id = int(msg.get("session_id", 0))
            write_json({"type": "ready", "session_id": session_id, "native_written": False})
        elif msg_type == "flush":
            write_json(
                {
                    "type": "final",
                    "session_id": session_id,
                    "text": "你好世界",
                    "replace_prev": False,
                    "noop": False,
                    "debug": None,
                }
            )
        elif msg_type == "shutdown":
            return 0
        # cancel / set_idle_timeout / lm_rescue_response are ignored in the fake worker.


if __name__ == "__main__":
    sys.exit(main())

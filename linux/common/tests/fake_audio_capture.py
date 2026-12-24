#!/usr/bin/env python3
"""Fake microphone command: emits continuous 16 kHz S16LE mono silence until killed."""

import sys
import time

CHUNK = b"\x00\x00" * 1600  # 0.1 s at 16 kHz mono


def main() -> int:
    try:
        while True:
            sys.stdout.buffer.write(CHUNK)
            sys.stdout.buffer.flush()
            time.sleep(0.05)
    except (BrokenPipeError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    sys.exit(main())

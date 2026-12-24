#!/usr/bin/env python3
"""Replay a 16 kHz mono S16LE PCM file in real time as a synthetic microphone.

Used by the Linux real-model acceptance tests through `CHIME_AUDIO_CAPTURE_CMD`.
After the file ends, continuous silence is written until the host kills the process.
"""

from __future__ import annotations

import os
import sys
import time

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = SAMPLE_RATE * 2
CHUNK_BYTES = 3_200  # 100 ms


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: replay_audio_capture.py <pcm-file>", file=sys.stderr)
        return 2
    path = sys.argv[1]
    try:
        pcm = open(path, "rb").read()
    except OSError:
        pcm = b""
    # Align to S16LE samples.
    pcm = pcm[: len(pcm) - (len(pcm) % 2)]
    start = time.monotonic()
    sent = 0
    try:
        while True:
            target = int((time.monotonic() - start) * BYTES_PER_SECOND)
            target = min(target, len(pcm))
            while sent < target:
                end = min(sent + CHUNK_BYTES, target)
                os.write(1, pcm[sent:end])
                sent = end
            if sent >= len(pcm):
                # Keep the capture stream alive (and silent) until the host stops recording.
                os.write(1, b"\x00\x00" * 1600)
                time.sleep(0.1)
            else:
                time.sleep(0.01)
    except (BrokenPipeError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    sys.exit(main())

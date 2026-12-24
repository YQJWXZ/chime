#!/usr/bin/env python3
"""Fake chime-rewrite-worker speaking the NDJSON load/rewrite protocol for E2E tests."""

import json
import sys


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            emit({"type": "error", "request_id": 0, "message": "invalid json"})
            continue
        msg_type = msg.get("type")
        if msg_type == "load":
            emit({"type": "ready", "model_dir": msg.get("model_dir", "")})
        elif msg_type == "rewrite":
            request_id = int(msg.get("request_id", 0))
            selected = str(msg.get("selected_text", ""))
            instruction = str(msg.get("instruction", ""))
            emit(
                {
                    "type": "delta",
                    "request_id": request_id,
                    "text": "改写:",
                    "tokens_generated": 1,
                }
            )
            emit(
                {
                    "type": "done",
                    "request_id": request_id,
                    "final_text": f"改写:{selected}->{instruction}",
                    "tokens_generated": 3,
                    "ttft_ms": 1,
                    "total_ms": 2,
                }
            )
        elif msg_type == "shutdown":
            return 0
        # cancel / set_idle_timeout are ignored in the fake worker.


if __name__ == "__main__":
    sys.exit(main())

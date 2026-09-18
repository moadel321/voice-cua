#!/usr/bin/env python
"""Latency per voice request, from logs/events.jsonl.

"End of speech" is the last moment the input audio was loud, so every number
here is an approximation to within about 100 ms. Typed requests from smoke.py
have no speech and are skipped.

Run: uv run python scripts/bench.py [how many recent requests, default 20]
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "logs" / "events.jsonl"


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    requests: dict[str, dict] = {}
    lines = LOG.read_text().splitlines() if LOG.exists() else []
    for line in lines:
        row = json.loads(line)
        event = row["event"]
        key = f"{event.get('delegation_id')}"
        if event.get("type") == "app.tool" and event.get("voice_end_to_call_ms") is not None:
            req = requests.setdefault(key, {"ts": row["ts"], "tools": [], "call": event["voice_end_to_call_ms"], "tool_ms": 0})
            req["tools"].append(event["tool"])
            if len(req["tools"]) == 1:
                req["done"] = event["voice_end_to_call_ms"] + event["tool_ms"]
            req["tool_ms"] += event["tool_ms"]
        elif event.get("type") == "app.reply" and key in requests:
            requests[key].setdefault("reply", event["voice_end_to_reply_ms"])

    rows = sorted(requests.values(), key=lambda r: r["ts"])[-limit:]
    if not rows:
        print("No voice requests in the log yet.")
        return
    print(f"{'time':<9}{'speech end to call':>20}{'to action done':>16}{'to spoken reply':>17}  tools")
    for r in rows:
        when = datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S")
        reply = f"{r['reply']} ms" if r.get("reply") is not None else "-"
        print(f"{when:<9}{r['call']:>17} ms{r['done']:>13} ms{reply:>17}  {', '.join(r['tools'])}")
    print(
        f"\nmedian over {len(rows)}: speech end to call {statistics.median(r['call'] for r in rows):.0f} ms, "
        f"to action done {statistics.median(r['done'] for r in rows):.0f} ms"
    )


if __name__ == "__main__":
    main()

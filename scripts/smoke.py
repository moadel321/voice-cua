#!/usr/bin/env python
"""End-to-end check without a microphone.

1. Starts a GPT-Live session over a WebSocket with the same config as the app.
2. Mutes and unmutes through the app's own code and waits for both acknowledgments.
3. Sends typed requests straight to the backend (OpenAI's documented typed-input
   path), runs the function calls through the app's own handler and cua-driver,
   and times each one.
4. Closes the session and prints the final usage.

Safe on a real desktop: it only opens Calculator, sends "close this window" only
after checking that Calculator is the frontmost window, then quits Calculator and
gives the focus back to the app you were in.

Turn-taking is not tested here. That needs a real voice, see README.

Run: uv run python scripts/smoke.py
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI

from server import app as srv
from server.desktop import Desktop

TIMEOUT = 45
SILENCE = b"\0" * 4800  # 100 ms of 24 kHz mono PCM16. OpenAI asks for a continuous input stream.


class Pump:
    """Feeds every event to the app's handler, then to whoever is waiting."""

    def __init__(self, conn) -> None:
        self.conn = conn
        self.queue: asyncio.Queue = asyncio.Queue()

    async def run(self) -> None:
        async for event in self.conn:
            await srv.handle_event(self.conn, event)
            self.queue.put_nowait(event)

    async def wait(self, match, timeout: float = TIMEOUT):
        deadline = time.monotonic() + timeout
        while True:
            event = await asyncio.wait_for(self.queue.get(), max(0.01, deadline - time.monotonic()))
            if event.type == "error":
                print("  error:", event.to_json()[:300])
            if match(event):
                return event


async def silence(conn) -> None:
    import base64

    chunk = base64.b64encode(SILENCE).decode()
    while True:
        await conn.session.input_audio.append(audio=chunk)
        await asyncio.sleep(0.1)


async def typed(pump: Pump, text: str) -> dict:
    """Queue a user message for the backend and follow it until the backend stops."""
    started = time.perf_counter()
    since = time.time()
    await pump.conn.response.item.create(
        item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
    )
    await pump.conn.response.create()
    first_call = answer = None
    spoken = ""
    had_call = False
    while True:
        event = await pump.wait(lambda e: e.type in {"response.event", "session.output_transcript.delta"})
        if event.type == "session.output_transcript.delta":
            spoken += event.delta
            continue
        nested = event.event
        kind = nested.get("type")
        if kind == "response.created":
            had_call = False
        elif kind == "response.output_item.done" and (nested.get("item") or {}).get("type") == "function_call":
            had_call = True
            first_call = first_call or (time.perf_counter() - started) * 1000
        elif kind == "response.output_text.delta":
            answer = (answer or "") + nested.get("delta", "")
        elif kind in {"response.completed", "response.incomplete", "response.failed"}:
            if kind != "response.completed":
                print("  backend ended:", json.dumps(nested)[:300])
            if not had_call:
                break
    backend_done = (time.perf_counter() - started) * 1000
    # GPT-Live speaks the result after the backend is done. Give it a moment.
    try:
        while True:
            event = await pump.wait(lambda e: e.type == "session.output_transcript.delta", timeout=2.5)
            spoken += event.delta
    except asyncio.TimeoutError:
        pass
    tools = [
        row["event"]
        for row in map(json.loads, srv.LOG_PATH.read_text().splitlines())
        if row["ts"] >= since and row["event"].get("type") == "app.tool"
    ]
    return {
        "text": text,
        "first_call_ms": first_call,
        "tools": [(t["tool"], t["arguments"], t["tool_ms"], t["result"]) for t in tools],
        "backend_done_ms": backend_done,
        "answer": answer,
        "spoken": spoken.strip(),
    }


def show(row: dict) -> None:
    first = f"{row['first_call_ms']:.0f} ms" if row["first_call_ms"] else "none"
    print(f"\n> {row['text']}\n  first tool call after {first}, backend done after {row['backend_done_ms']:.0f} ms")
    for name, args, ms, result in row["tools"]:
        print(f"  tool {name} {args} took {ms} ms -> {json.dumps(result)[:160]}")
    print(f"  backend answer: {row['answer']!r}\n  spoken: {row['spoken']!r}")


async def main() -> int:
    srv.load_dotenv(srv.ROOT / ".env", override=True)
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is empty in .env")
        return 1
    ok = True
    async with Desktop() as desktop:
        srv.desktop = desktop
        before = await desktop.get_desktop_context()
        config = srv.session_config()
        config["audio"] = {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": srv.VOICE}}
        async with AsyncOpenAI(max_retries=0) as client, client.live.connect() as conn:
            pump = Pump(conn)
            reader = asyncio.create_task(pump.run())
            srv.live.conn = conn
            t0 = time.perf_counter()
            await conn.session.start(session=config, event_id="smoke_start")
            started = await pump.wait(lambda e: e.type in {"session.started", "error"})
            if started.type != "session.started":
                return 1
            print(f"session.started after {(time.perf_counter() - t0) * 1000:.0f} ms, id {started.session.id}")
            feeder = asyncio.create_task(silence(conn))

            await srv.set_muted(True)
            await pump.wait(lambda e: e.type == "session.input_audio.muted", timeout=10)
            await srv.set_muted(False)
            await pump.wait(lambda e: e.type == "session.input_audio.unmuted", timeout=10)
            print("mute and unmute acknowledged")

            try:
                row = await typed(pump, "Open Calculator")
                show(row)
                ok &= any(name == "open_app" for name, *_ in row["tools"])
                ctx = await desktop.get_desktop_context()
                if ctx["frontmost_app"] == "Calculator":
                    for text in ("Click the 7 button", "Close this window"):
                        if (await desktop.get_desktop_context())["frontmost_app"] != "Calculator":
                            print(f"\nCalculator is not in front, skipped {text!r}")
                            ok = False
                            break
                        row = await typed(pump, text)
                        show(row)
                        ok &= bool(row["tools"])
                else:
                    print(f"\nCalculator is not in front ({ctx['frontmost_app']}), skipped the click and close steps")
                    ok = False
                row = await typed(pump, "What apps are open right now?")
                show(row)
            finally:
                feeder.cancel()
                subprocess.run(["osascript", "-e", 'quit app "Calculator"'], capture_output=True)
                if before["frontmost_app"]:
                    subprocess.run(["osascript", "-e", f'tell application "{before["frontmost_app"]}" to activate'], capture_output=True)
                await conn.session.close()
                try:
                    closed = await pump.wait(lambda e: e.type == "session.closed", timeout=15)
                    print("\nsession.closed, usage:", closed.to_json()[:400])
                except asyncio.TimeoutError:
                    print("\nno session.closed within 15 s")
                    ok = False
                reader.cancel()
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

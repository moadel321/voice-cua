#!/usr/bin/env python
"""Voice-to-action latency, measured with synthesized speech. Touches nothing on the desktop.

Speaks each sentence with the macOS `say` voice, streams it to a real GPT-Live session at
real-time pace (the documented WebSocket audio path), and times, from the end of the speech:
  transcript   the last piece of the input transcript arrived
  handoff      GPT-Live handed the request to the backend (session.delegation.created)
  tool call    the backend's first function call arrived, which is when the action would start
Tool calls are answered with a canned "ok", so no app is opened, closed or clicked.

Synthesized speech is fluent, so GPT-Live ends the turn faster than it does for real, hesitant
speech. Use the numbers to compare settings with each other, not as the real-life figure.
`[[slnc 600]]` inside a sentence is a 600 ms pause, to check that it does not act on half a sentence.

Examples:
  uv run python scripts/voice_bench.py
  uv run python scripts/voice_bench.py --live-prompt eager --runs 4
  uv run python scripts/voice_bench.py --tier priority
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI

from server import app as srv
from server import prompts
from server.desktop import Desktop

RATE = 24000
CHUNK = RATE // 10 * 2  # 100 ms of mono PCM16
SENTENCES = [
    "Close this window",
    "Open the third tab in Chrome",
    "Okay, can you [[slnc 600]] open the calculator",
]

# The default prompt tells GPT-Live to be patient. This variant tells it that requests are short commands.
EAGER = prompts.LIVE_INSTRUCTIONS.replace(
    "Keep listening while the user pauses to think. Do not answer half a sentence.\n",
    "Requests are short commands. The moment a command is complete, hand it to the backend. Do not wait for more words.\n",
)


def synthesize(sentence: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        aiff, wav = f"{tmp}/s.aiff", f"{tmp}/s.wav"
        subprocess.run(["say", "-v", "Samantha", "-o", aiff, sentence], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", "1", aiff, wav], check=True)
        with wave.open(wav) as fh:
            audio = fh.readframes(fh.getnframes())
    # Cut the silence `say` leaves at both ends, so "end of speech" is where the voice really stops.
    samples = memoryview(audio).cast("h")
    loud = [i for i in range(0, len(samples), 24) if abs(samples[i]) > 500]
    return audio[loud[0] * 2 : (loud[-1] + 240) * 2] if loud else audio


class FakeDesktop:
    """Same app names as the real desktop, but every tool call just says ok."""

    def __init__(self, names: list[str]) -> None:
        self._names = names

    def installed_names(self) -> list[str]:
        return self._names

    async def dispatch(self, name: str, arguments: str | dict) -> tuple[dict, float]:
        return {"ok": True, "sent": True, "window_before": "Finder: Downloads", "window_after": "Finder: Desktop"}, 0.0


class Bench:
    def __init__(self, conn) -> None:
        self.conn = conn
        self.speech: asyncio.Queue[bytes] = asyncio.Queue()
        self.speech_end: float | None = None
        self.marks: dict[str, float] = {}
        self.heard = ""
        self.said = ""
        self.calls: list[str] = []

    async def feed(self) -> None:
        """A continuous stream, as OpenAI asks for: silence, with speech chunks when there are any."""
        next_tick = time.perf_counter()
        pending: list[bytes] = []
        speaking = False
        while True:
            while not self.speech.empty():
                audio = self.speech.get_nowait()
                pending = [audio[i : i + CHUNK] for i in range(0, len(audio), CHUNK)]
                speaking = True
            chunk = pending.pop(0) if pending else b"\0" * CHUNK
            chunk = chunk.ljust(CHUNK, b"\0")
            await self.conn.session.input_audio.append(audio=base64.b64encode(chunk).decode())
            if speaking and not pending:
                self.speech_end, speaking = time.perf_counter(), False
            next_tick += 0.1
            await asyncio.sleep(max(0.0, next_tick - time.perf_counter()))

    def mark(self, name: str) -> None:
        if self.speech_end:
            self.marks.setdefault(name, (time.perf_counter() - self.speech_end) * 1000)

    async def read(self) -> None:
        async for event in self.conn:
            kind = event.type
            if kind == "session.input_transcript.delta":
                self.heard += event.delta
                if self.speech_end:
                    self.marks["transcript"] = (time.perf_counter() - self.speech_end) * 1000
            elif kind == "session.delegation.created":
                self.mark("handoff")
            elif kind == "session.output_transcript.delta":
                self.said += event.delta
                self.mark("first word back")
            elif kind == "response.event":
                item = event.event.get("item") or {}
                if event.event.get("type") == "response.output_item.done" and item.get("type") == "function_call":
                    self.mark("tool call")
                    if self.speech_end:
                        self.marks["last tool call"] = (time.perf_counter() - self.speech_end) * 1000
                    self.calls.append(f"{item.get('name')} {item.get('arguments')}")
            elif kind == "error":
                print("  error:", event.to_json()[:300])
            await srv.handle_event(self.conn, event)

    async def say(self, audio: bytes, settle: float) -> dict:
        self.marks, self.heard, self.said, self.calls = {}, "", "", []
        self.speech_end = None  # the feeder stamps it when the last speech chunk is out
        await self.speech.put(audio)
        await asyncio.sleep(len(audio) / 2 / RATE + settle)
        return {"marks": dict(self.marks), "heard": self.heard.strip(), "said": self.said.strip(), "calls": list(self.calls)}


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--live-prompt", choices=["default", "eager"], default="default")
    parser.add_argument("--tier", default=srv.SERVICE_TIER, help="backend service tier, e.g. priority")
    parser.add_argument("--model", default=srv.BACKEND_MODEL)
    parser.add_argument("--effort", default=srv.BACKEND_EFFORT)
    parser.add_argument("sentences", nargs="*", default=SENTENCES)
    args = parser.parse_args()

    srv.load_dotenv(srv.ROOT / ".env", override=True)
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is empty in .env")
        return 1
    async with Desktop() as real:
        names = real.installed_names()
    srv.desktop = FakeDesktop(names)  # type: ignore[assignment]
    srv.BACKEND_MODEL, srv.BACKEND_EFFORT, srv.SERVICE_TIER = args.model, args.effort, args.tier
    config = srv.session_config()
    config["audio"] = {"format": {"type": "audio/pcm", "rate": RATE}, "output": {"voice": srv.VOICE}}
    if args.live_prompt == "eager":
        config["instructions"] = EAGER
    clips = {s: synthesize(s) for s in args.sentences}

    print(f"live prompt={args.live_prompt}  backend={args.model} effort={args.effort} tier={args.tier or 'default'}  runs={args.runs}")
    results: dict[str, list[dict]] = {s: [] for s in args.sentences}
    async with AsyncOpenAI(max_retries=0) as client, client.live.connect() as conn:
        bench = Bench(conn)
        srv.live.conn = conn
        reader = asyncio.create_task(bench.read())
        await conn.session.start(session=config, event_id="bench_start")
        await asyncio.sleep(2.0)
        feeder = asyncio.create_task(bench.feed())
        await asyncio.sleep(1.5)
        try:
            for _ in range(args.runs):
                for sentence, audio in clips.items():
                    results[sentence].append(await bench.say(audio, settle=7.0))
        finally:
            feeder.cancel()
            await conn.session.close()
            await asyncio.sleep(1.0)
            reader.cancel()

    for sentence, runs in results.items():
        print(f"\n{sentence!r}")
        for run in runs:
            marks = "  ".join(f"{k} {v:5.0f} ms" for k, v in run["marks"].items())
            print(f"  {marks}\n     heard {run['heard']!r} | said {run['said']!r} | {'; '.join(run['calls']) or 'NO TOOL CALL'}")
        for key in ("transcript", "handoff", "tool call", "last tool call"):
            values = [r["marks"][key] for r in runs if key in r["marks"]]
            if values:
                print(f"  median {key}: {statistics.median(values):.0f} ms over {len(values)} of {len(runs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

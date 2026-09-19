"""Hearing: the microphone, end-of-speech detection, and the Parakeet helper.

Nothing here talks to the cloud. Speech recognition is NVIDIA Parakeet Unified, the CoreML
build that VoiceInk/FluidAudio already keeps on this Mac, run by the small Swift helper in
`ears/`. End of speech is decided here, by a Silero voice-activity model and two timers.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import suppress
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HELPER = ROOT / "ears" / ".build" / "release" / "ears"
RATE = 16_000
CHUNK = 512  # samples per voice-activity decision, 32 ms
CHUNK_MS = CHUNK * 1000 / RATE


# ---------------------------------------------------------------- end of speech


@dataclass
class Event:
    kind: str  # "start" | "pause" | "resumed" | "settled"
    audio: bytes = b""  # 16-bit mono, the utterance so far (on "pause" and "settled")
    speech_end: float = 0.0  # time.monotonic() of the last chunk that held speech


class Endpointer:
    """Turns a stream of speech probabilities into start / pause / resumed / settled.

    pause    fires after `fast_ms` of silence. Work may start (transcribe, ask the model).
    resumed  fires if speech comes back before `safe_ms`: the sentence was not over.
    settled  fires after `safe_ms` of silence. The utterance is closed.
    """

    def __init__(self, fast_ms: int = 300, safe_ms: int = 700, start_chunks: int = 3, pre_roll_ms: int = 300,
                 threshold: float = 0.5) -> None:
        self.fast_ms, self.safe_ms = fast_ms, safe_ms
        self.start_chunks, self.threshold = start_chunks, threshold
        self._pre = deque(maxlen=max(1, int(pre_roll_ms / CHUNK_MS)))
        self._audio = bytearray()
        self._speaking = False
        self._paused = False
        self._run = 0  # speech chunks in a row while idle
        self._silence_ms = 0.0
        self._speech_end = 0.0

    def feed(self, prob: float, chunk: bytes, now: float | None = None) -> list[Event]:
        now = time.monotonic() if now is None else now
        speech = prob >= self.threshold
        events: list[Event] = []
        if not self._speaking:
            self._pre.append(chunk)
            self._run = self._run + 1 if speech else 0
            if self._run >= self.start_chunks:
                self._speaking, self._paused, self._silence_ms = True, False, 0.0
                self._audio = bytearray(b"".join(self._pre))
                self._speech_end = now
                events.append(Event("start"))
            return events

        self._audio += chunk
        if speech:
            self._speech_end, self._silence_ms = now, 0.0
            if self._paused:
                self._paused = False
                events.append(Event("resumed"))
            return events

        self._silence_ms += CHUNK_MS
        if not self._paused and self._silence_ms >= self.fast_ms:
            self._paused = True
            events.append(Event("pause", bytes(self._audio), self._speech_end))
        if self._silence_ms >= self.safe_ms:
            events.append(Event("settled", bytes(self._audio), self._speech_end))
            self.reset()
        return events

    def reset(self) -> None:
        self._speaking = self._paused = False
        self._run, self._silence_ms = 0, 0.0
        self._audio = bytearray()
        self._pre.clear()


# ---------------------------------------------------------------- speech to text


class Transcriber:
    """Talks to the Swift helper over stdin/stdout. One utterance in, one line of text out."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self.load_ms = 0

    async def start(self) -> None:
        if not HELPER.exists():
            raise RuntimeError(f"{HELPER} is missing. Build it: cd ears && swift build -c release")
        self._proc = await asyncio.create_subprocess_exec(
            str(HELPER), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        ready = await self._reply()
        if not ready.get("ready"):
            raise RuntimeError(f"Parakeet helper failed: {ready}")
        self.load_ms = ready.get("load_ms", 0)

    async def _reply(self) -> dict:
        assert self._proc and self._proc.stdout
        while True:
            line = await self._proc.stdout.readline()
            if not line:
                raise RuntimeError("Parakeet helper exited")
            if line.startswith(b"@@"):
                return json.loads(line[2:])

    async def transcribe(self, pcm16: bytes) -> tuple[str, float]:
        """16-bit mono 16 kHz in. Returns the text and the helper's own time in ms."""
        assert self._proc and self._proc.stdin
        samples = (np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0).tobytes()
        async with self._lock:
            self._proc.stdin.write(f"{len(samples) // 4}\n".encode() + samples)
            await self._proc.stdin.drain()
            reply = await self._reply()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["text"].strip(), float(reply["ms"])

    async def close(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.stdin.close()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3)
            except asyncio.TimeoutError:
                self._proc.kill()


# ---------------------------------------------------------------- audio sources


async def microphone(queue: asyncio.Queue) -> None:
    """Puts 32 ms chunks of 16-bit mono audio on the queue until cancelled.

    First choice is the helper's microphone, which removes what this Mac is playing itself: a
    video that was playing got heard as requests. ECHO_CANCEL=0, or any trouble with it, gives
    the plain microphone.
    """
    if os.getenv("ECHO_CANCEL", "1") != "0" and HELPER.exists():
        problem = await echo_cancelled_microphone(queue)
        print(f"  (echo cancellation is off: {problem}. Using the plain microphone.)")
    import sounddevice as sd

    loop = asyncio.get_running_loop()

    def on_audio(indata, frames, when, status) -> None:  # runs on the audio thread
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=CHUNK, callback=on_audio):
        await asyncio.Event().wait()


async def echo_cancelled_microphone(queue: asyncio.Queue) -> str:
    """Runs until cancelled. Returns only when it cannot work, with the reason."""
    proc = await asyncio.create_subprocess_exec(
        str(HELPER), "--mic", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL
    )
    assert proc.stdout and proc.stderr
    try:
        first = b""
        try:
            while len(first) < RATE * 2:  # one second: all zeros means macOS gave it no microphone
                first += await asyncio.wait_for(proc.stdout.readexactly(CHUNK * 2), timeout=5)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError):
            return (await proc.stderr.read()).decode(errors="replace").strip()[-200:] if proc.returncode is not None else "no audio came"
        if not any(first):
            return "it only gave silence"
        print("  (echo cancellation is on: what this Mac plays is not heard)")
        for start in range(0, len(first), CHUNK * 2):
            queue.put_nowait(first[start : start + CHUNK * 2])
        while True:
            try:
                queue.put_nowait(await proc.stdout.readexactly(CHUNK * 2))
            except asyncio.IncompleteReadError:
                return "the helper stopped"
    finally:
        with suppress(ProcessLookupError):
            proc.kill()


async def wav_file(queue: asyncio.Queue, pcm16: bytes, lead_ms: int = 400, tail_ms: int = 1500) -> None:
    """Plays a clip into the queue at real-time pace, with silence around it. For tests and benchmarks."""
    silence = b"\0" * (CHUNK * 2)
    chunks = [silence] * int(lead_ms / CHUNK_MS)
    chunks += [pcm16[i : i + CHUNK * 2].ljust(CHUNK * 2, b"\0") for i in range(0, len(pcm16), CHUNK * 2)]
    chunks += [silence] * int(tail_ms / CHUNK_MS)
    next_tick = time.monotonic()
    for chunk in chunks:
        queue.put_nowait(chunk)
        next_tick += CHUNK_MS / 1000
        await asyncio.sleep(max(0.0, next_tick - time.monotonic()))

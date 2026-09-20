"""Voice control without GPT-Live: Parakeet on this Mac hears, qwen-3.8-27b on Cerebras decides,
cua-driver acts.

Run:   uv run python -m local.app
Test:  uv run python -m local.app --dry-run --say "Open Google Chrome" "Close this window"
       (--say speaks each sentence with the macOS voice into the pipeline instead of the microphone,
        --dry-run answers every tool call with "ok" so nothing on the desktop is touched)

Tap Right Option to mute or unmute (needs Input Monitoring for your terminal).
It only talks when something failed or it has to ask. --no-voice keeps it silent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
import time
import wave
from contextlib import suppress
from pathlib import Path

from dotenv import load_dotenv
from pysilero_vad import SileroVoiceActivityDetector

from local.brain import Brain, Outcome
from local.ears import CHUNK, Endpointer, Event, Transcriber, microphone, wav_file
from local.runlog import RunLog
from local.voice import Voice
from server.desktop import Desktop

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "local_events.jsonl"  # every launch, one line per thing heard
RUNS = ROOT / "logs" / "runs"  # one readable file per launch


class DryDesktop:
    """Real app names, but every tool call just answers ok. For benchmarks.

    The two tools that only read (the Dock, what is in front) run for real when a desktop is given.
    """

    def __init__(self, names: list[str], real: Desktop | None = None) -> None:
        self._names, self._real = names, real

    def installed_names(self) -> list[str]:
        return self._names

    def begin_request(self) -> None:
        pass

    async def dispatch(self, name: str, arguments) -> tuple[dict, float]:
        if self._real and name in {"get_dock", "get_desktop_context"}:
            return await self._real.dispatch(name, arguments)
        return {"accepted": True, "verified": False, "dry_run": True}, 0.0


def synthesize(sentence: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["say", "-v", "Samantha", "-o", f"{tmp}/s.aiff", sentence], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", f"{tmp}/s.aiff", f"{tmp}/s.wav"], check=True)
        with wave.open(f"{tmp}/s.wav") as fh:
            return fh.readframes(fh.getnframes())


class App:
    def __init__(self, ears: Transcriber, brain: Brain, fast_ms: int, safe_ms: int, runlog: RunLog | None = None, voice: Voice | None = None) -> None:
        self.ears, self.brain, self.runlog, self.voice = ears, brain, runlog, voice
        self.speaking = False
        self.queue: asyncio.Queue | None = None
        self.heard_myself = False
        self.endpointer = Endpointer(fast_ms=fast_ms, safe_ms=safe_ms)
        self.vad = SileroVoiceActivityDetector()
        self.muted = False
        self.task: asyncio.Task | None = None
        self.settled = asyncio.Event()
        self.resumed = asyncio.Event()
        self.done_in_sentence: list[str] = []
        self.acting = False  # a tool is running right now, so the task must not be cancelled
        self.results: list[dict] = []

    # -------------------------------------------------------- audio in

    async def run(self, queue: asyncio.Queue) -> None:
        pending = b""
        self.queue = queue
        while True:
            pending += await queue.get()
            while len(pending) >= CHUNK * 2:
                chunk, pending = pending[: CHUNK * 2], pending[CHUNK * 2 :]
                if self.muted or self.speaking:
                    continue
                for event in self.endpointer.feed(self.vad(chunk), chunk):
                    await self.on_event(event)
                if self.heard_myself:  # on_event waited while the voice spoke: what is left over is that voice
                    pending, self.heard_myself = b"", False

    async def on_event(self, event: Event) -> None:
        if event.kind == "start":
            self.settled.clear()
            self.resumed.clear()
        elif event.kind == "resumed":
            self.resumed.set()  # anything still waiting at the gate is dropped
            if self.task and not self.task.done() and not self.acting:
                self.task.cancel()  # still transcribing or asking the model about half a sentence
        elif event.kind == "pause":
            if self.task and not self.task.done():
                with suppress(asyncio.CancelledError, Exception):
                    await self.task
            self.resumed.clear()
            self.task = asyncio.create_task(self.handle(event))
        elif event.kind == "settled":
            self.settled.set()
            if self.task:
                with suppress(asyncio.CancelledError, Exception):
                    await self.task
            self.done_in_sentence.clear()

    # -------------------------------------------------------- one utterance

    async def gate(self, safe: bool) -> bool:
        if self.resumed.is_set():
            return False
        if safe or self.settled.is_set():
            return True
        waiters = [asyncio.create_task(self.settled.wait()), asyncio.create_task(self.resumed.wait())]
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        for waiter in waiters:
            waiter.cancel()
        return self.settled.is_set() and not self.resumed.is_set()

    async def handle(self, event: Event) -> None:
        text, stt_ms = await self.ears.transcribe(event.audio)
        heard_at = time.monotonic()
        if not text:
            return
        print(f'\n● heard   "{text}"   ({stt_ms:.0f} ms to transcribe)')
        request = text
        if self.done_in_sentence:
            request += f"\n(Already done for the first part of this sentence: {'; '.join(self.done_in_sentence)}. Do only what is still missing.)"

        first_action: list[float] = []

        async def gate(safe: bool) -> bool:
            self.acting = False
            allowed = await self.gate(safe)
            if allowed and not first_action:
                first_action.append(time.monotonic())
            self.acting = allowed
            return allowed

        outcome, failed = Outcome(), ""
        try:
            outcome = await self.brain.handle(request, gate)
        except asyncio.CancelledError:
            self.record(text, event, heard_at, stt_ms, outcome, first_action, "you kept talking, dropped while asking the model")
            raise
        except Exception as err:  # a cloud hiccup must not kill the listener
            print(f"  ✗ model call failed: {err}")
            failed = f"model call failed: {err}"
            outcome.finish("failure", "The request failed. Please try again.")
        finally:
            self.acting = False
        for step in outcome.steps:
            lane = "safe, ran at once" if step.safe else f"risky, waited {step.wait_ms:.0f} ms for silence"
            print(f"  → {step.tool} {json.dumps(step.args)}   [{lane}]   {json.dumps(step.result)[:110]}")
            self.done_in_sentence.append(f"{step.tool} {json.dumps(step.args)}")
        if outcome.cancelled:
            print("  … you kept talking, dropped what was waiting")
            failed = "you kept talking, dropped what was waiting for silence"
        elif outcome.reply_kind == "failure":
            failed = outcome.answer
            print(f"  ✗ {outcome.answer}")
        elif outcome.should_speak:
            print(f"  · {outcome.answer}")
        elif not outcome.steps and not failed:
            print(f"  · no action ({outcome.answer or 'nothing to do'})")
            failed = "unfinished, or not a request (the model chose wait)" if outcome.answer == "WAIT" else ""
        record = self.record(text, event, heard_at, stt_ms, outcome, first_action, failed)
        if record["voice_end_to_action_ms"] is not None:
            print(f"  ⏱ first tool started {record['voice_end_to_action_ms']} ms after you stopped "
                  f"(transcribe {record['stt_ms']} ms, model {record['llm_ms']} ms)")
        if self.voice and outcome.should_speak:
            await self.say(outcome.answer)

    async def say(self, sentence: str) -> None:
        """A failure or a question, out loud. The microphone is ignored meanwhile, or it would hear itself.

        The audio loop stands still while this runs (it waits for this task), so the microphone's
        chunks pile up in the queue. They hold this voice and are thrown away: in the first live run
        every spoken answer came back as the next request.
        """
        assert self.voice
        self.speaking = True
        try:
            spoke = await self.voice.say(sentence)
            print(f"  🔈 {spoke}")
            if self.runlog:
                self.runlog.note(f"**Spoken:** {sentence} ({spoke})")
            await asyncio.sleep(0.25)  # the room and the speaker are a little behind
        finally:
            while self.queue and not self.queue.empty():
                self.queue.get_nowait()
            self.heard_myself = True
            self.endpointer.reset()
            self.speaking = False

    def record(self, text: str, event: Event, heard_at: float, stt_ms: float, outcome: Outcome, first_action: list[float], no_action: str) -> dict:
        record = {
            "ts": time.time(),
            "text": text,
            "already_done": list(self.done_in_sentence[: len(self.done_in_sentence) - len(outcome.steps)]),
            "silence_before_work_ms": round((heard_at - event.speech_end) * 1000 - stt_ms),
            "stt_ms": round(stt_ms),
            "llm_ms": round(outcome.llm_ms_first),
            "voice_end_to_action_ms": round((first_action[0] - event.speech_end) * 1000) if first_action else None,
            "voice_end_to_first_tool_ms": round((outcome.first_tool_at - event.speech_end) * 1000) if outcome.first_tool_at else None,
            "voice_end_to_last_tool_ms": round((outcome.last_tool_at - event.speech_end) * 1000) if outcome.last_tool_at else None,
            "voice_end_to_verified_completion_ms": round((outcome.verified_at - event.speech_end) * 1000) if outcome.verified_at else None,
            "status": outcome.status,
            "reply_kind": outcome.reply_kind,
            "reasoning": outcome.reasoning,
            "steps": [{"tool": s.tool, "args": s.args, "result": s.result, "safe": s.safe, "llm_ms": round(s.llm_ms), "wait_ms": round(s.wait_ms), "tool_ms": round(s.tool_ms)} for s in outcome.steps],
            "cancelled": outcome.cancelled,
            "answer": outcome.answer,
            "no_action": no_action,
        }
        self.results.append(record)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.runlog:
            self.runlog.add(record)
        return record


def start_mute_key(app: App, loop: asyncio.AbstractEventLoop):
    from pynput import keyboard

    state = {"at": 0.0, "other": False}

    def on_press(key) -> None:
        if key == keyboard.Key.alt_r:
            state.update(at=time.monotonic(), other=False)
        else:
            state["other"] = True

    def on_release(key) -> None:
        if key == keyboard.Key.alt_r and not state["other"] and time.monotonic() - state["at"] < 0.4:
            loop.call_soon_threadsafe(toggle_mute, app)

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


def toggle_mute(app: App) -> None:
    app.muted = not app.muted
    app.endpointer.reset()
    print("\n🔇 muted" if app.muted else "\n🎙  listening")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--say", nargs="+", metavar="SENTENCE", help="speak these with the macOS voice instead of using the microphone")
    parser.add_argument("--dry-run", action="store_true", help="do not touch the desktop")
    parser.add_argument("--no-voice", action="store_true", help="never speak, not even when something failed")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")  # a value given on the command line wins over .env
    fast_ms, safe_ms = int(os.getenv("FAST_SILENCE_MS", "300")), int(os.getenv("SAFE_SILENCE_MS", "700"))

    async with Desktop() as real:
        desktop = DryDesktop(real.installed_names(), real) if args.dry_run else real
        ears = Transcriber()
        await ears.start()
        brain = Brain(desktop, real.installed_names())  # type: ignore[arg-type]
        print(f"Parakeet Unified ready in {ears.load_ms} ms (from VoiceInk's model folder, nothing downloaded)")
        print(f"Model {brain.model} at {brain.client.base_url}")
        try:
            print(f"Model warm-up call: {await brain.warm_up():.0f} ms")
        except Exception as err:
            print(f"✗ cannot reach the model: {err}\n  Check LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env")
            await ears.close()
            return
        print(f"Acts after {fast_ms} ms of silence. Risky actions wait for {safe_ms} ms."
              + ("  DRY RUN: nothing on the desktop is touched." if args.dry_run else ""))

        runlog = RunLog(RUNS, {
            "model": f"{brain.model} at {brain.client.base_url}, reasoning effort {brain.effort}",
            "hearing": f"Parakeet Unified, acts after {fast_ms} ms of silence, risky actions after {safe_ms} ms",
            "input": "macOS voice (--say)" if args.say else "microphone",
            "desktop": "dry run, nothing is touched" if args.dry_run else "real",
            "voice": "off" if args.no_voice or args.say else f"Kokoro-82M {os.getenv('TTS_VOICE', 'af_heart')}, answers, failures and questions; action acknowledgments silent",
        })
        print(f"Log of this run: {runlog.path.relative_to(ROOT)}")
        voice = None if args.no_voice or args.say else Voice()
        if voice:
            warming = voice.start()  # about 2 s, in the background: the macOS voice fills in until then
            warming.add_done_callback(lambda f: print(f"  (voice failed to load: {f.exception()}. Using the macOS voice.)" if f.exception()
                                                      else f"  (voice ready: Kokoro {voice.name}, {voice.ready_ms:.0f} ms to load)"))
        app = App(ears, brain, fast_ms, safe_ms, runlog, voice)
        queue: asyncio.Queue = asyncio.Queue()
        runner = asyncio.create_task(app.run(queue))
        listener = None
        try:
            if args.say:
                for sentence in args.say:
                    await wav_file(queue, synthesize(sentence))
                    await asyncio.sleep(0.2)
                    if app.task:
                        with suppress(Exception):
                            await app.task
            else:
                with suppress(Exception):
                    listener = start_mute_key(app, asyncio.get_running_loop())
                print("🎙  listening. Just talk. Tap Right Option to mute. Ctrl+C to quit.")
                await microphone(queue)
        finally:
            runner.cancel()
            if listener:
                listener.stop()
            if voice:
                voice.close()
            await ears.close()
            runlog.close()
        timed = [r["voice_end_to_action_ms"] for r in app.results if r["voice_end_to_action_ms"] is not None]
        if timed:
            timed.sort()
            print(f"\n{len(timed)} requests with tools. Voice end to first tool: median {timed[len(timed) // 2]} ms, "
                  f"fastest {timed[0]} ms, slowest {timed[-1]} ms")


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        asyncio.run(main())

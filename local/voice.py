"""The voice: Kokoro-82M on this Mac, through MLX. It replaced the macOS `say` voice.

The weights come from the Hugging Face cache (prince-canuma/Kokoro-82M) and nothing is downloaded.
Once warm, a sentence takes about 150 ms to make, 20 times faster than it takes to say it. The first
sentence after a launch is slow (the pipeline compiles), so it is made at startup, in the background.
Until that is done, and whenever Kokoro fails, the macOS voice speaks instead.
"""

from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor

MODEL = "prince-canuma/Kokoro-82M"
RATE = 24_000


class Voice:
    def __init__(self) -> None:
        self.name = os.getenv("TTS_VOICE", "af_heart")
        self.speed = float(os.getenv("TTS_SPEED", "1.1"))
        self.ready_ms: float | None = None
        self.last_ms = 0.0  # how long the first sound of the last sentence took
        self._model = None
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice")  # MLX stays on one thread

    def start(self) -> asyncio.Future:
        """Loads and warms the model in the background. The app does not wait for it."""
        return asyncio.get_running_loop().run_in_executor(self._thread, self._load)

    def _load(self) -> None:
        started = time.perf_counter()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the model is in the cache: never go looking online
        from mlx_audio.tts.utils import load_model

        model = load_model(MODEL)
        for _ in model.generate(text="Ready.", voice=self.name, speed=self.speed, lang_code=self.name[0]):
            pass
        self._model = model
        self.ready_ms = (time.perf_counter() - started) * 1000

    def _speak(self, sentence: str) -> None:
        import numpy as np
        import sounddevice as sd

        started = time.perf_counter()
        self.last_ms = 0.0
        with sd.OutputStream(samplerate=RATE, channels=1, dtype="float32") as out:
            for part in self._model.generate(text=sentence, voice=self.name, speed=self.speed, lang_code=self.name[0]):
                self.last_ms = self.last_ms or (time.perf_counter() - started) * 1000
                out.write(np.asarray(part.audio, dtype=np.float32).reshape(-1, 1))
            out.write(np.zeros((RATE // 10, 1), dtype=np.float32))  # or the last word is clipped

    async def say(self, sentence: str) -> str:
        """Speaks and returns when the sound is over. Returns which voice spoke."""
        if self._model is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(self._thread, self._speak, sentence)
                return f"kokoro {self.name}, first sound after {self.last_ms:.0f} ms"
            except Exception as err:
                print(f"  (Kokoro failed: {err}. Using the macOS voice.)")
        proc = await asyncio.create_subprocess_exec("say", "-r", "210", sentence)
        try:
            await proc.wait()
        finally:
            if proc.returncode is None:
                proc.kill()
        return "macOS say"

    def close(self) -> None:
        self._thread.shutdown(wait=False, cancel_futures=True)

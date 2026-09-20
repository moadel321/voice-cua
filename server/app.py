"""Local server for the voice demo.

  Browser  <-> OpenAI : WebRTC audio + the `oai-events` data channel (captions).
  This app <-> OpenAI : sideband WebSocket on the same GPT-Live session. It receives the
                        backend's function calls, runs them through cua-driver, returns the
                        results, and owns the mute state.

GPT-Live-1 does all turn-taking. Nothing here decides when the user is done talking.
The input level tracking below only feeds the latency log.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from openai import APIError, AsyncOpenAI

from server.desktop import TOOLS, Desktop
from server.prompts import LIVE_INSTRUCTIONS, backend_instructions

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
LOG_PATH = ROOT / "logs" / "events.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

VOICE = os.getenv("LIVE_VOICE", "marin")
BACKEND_MODEL = os.getenv("BACKEND_MODEL", "gpt-5.6-luna")
BACKEND_EFFORT = os.getenv("BACKEND_EFFORT", "none")
SERVICE_TIER = os.getenv("BACKEND_SERVICE_TIER", "")
IDLE_MINUTES = float(os.getenv("IDLE_MINUTES", "10"))
GLOBAL_MUTE_KEY = os.getenv("GLOBAL_MUTE_KEY", "1") == "1"
MAX_STEPS = 6  # tool calls per delegated request
VOICE_PEAK = 1500  # 16-bit peak that counts as speech, for the latency log only


@dataclass
class Live:
    """The one GPT-Live session this server looks after."""

    session_id: str | None = None
    conn: Any = None
    task: asyncio.Task | None = None
    muted: bool = False
    last_tool: str = ""
    last_voice: float = 0.0  # wall clock of the last loud input audio
    last_activity: float = field(default_factory=time.monotonic)
    pending: dict[str, list[asyncio.Task]] = field(default_factory=dict)
    steps: dict[str, int] = field(default_factory=dict)
    reply_timed: set[str] = field(default_factory=set)

    @property
    def connected(self) -> bool:
        return self.conn is not None

    def public(self) -> dict:
        return {"connected": self.connected, "muted": self.muted, "last_tool": self.last_tool}


live = Live()
desktop: Desktop | None = None
subscribers: set[asyncio.Queue] = set()
_client: AsyncOpenAI | None = None
_log_lock = asyncio.Lock()


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        load_dotenv(ROOT / ".env", override=True)  # picks up a key pasted after the server started
        if not os.getenv("OPENAI_API_KEY"):
            raise HTTPException(503, "OPENAI_API_KEY is empty. Paste it into .env and click Start again.")
        _client = AsyncOpenAI(max_retries=0)
    return _client


async def log_event(direction: str, payload: Any) -> None:
    line = json.dumps({"ts": time.time(), "dir": direction, "event": payload}, ensure_ascii=False, default=str)
    async with _log_lock:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def broadcast(extra: dict | None = None) -> None:
    message = {**live.public(), **(extra or {})}
    for queue in subscribers:
        queue.put_nowait(message)


# ---------------------------------------------------------------- session


def session_config() -> dict:
    assert desktop
    responses: dict[str, Any] = {
        "model": BACKEND_MODEL,
        "instructions": backend_instructions(desktop.installed_names()),
        "tools": TOOLS,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "reasoning": {"effort": BACKEND_EFFORT},
        "text": {"verbosity": "low"},
        "max_output_tokens": 400,
    }
    if SERVICE_TIER:
        responses["service_tier"] = SERVICE_TIER
    return {
        "model": "gpt-live-1",
        "instructions": LIVE_INSTRUCTIONS,
        "audio": {"output": {"voice": VOICE}},  # WebRTC negotiates the audio format itself
        "delegation": {"type": "responses", "responses": responses},
    }


async def sideband_loop(session_id: str) -> None:
    try:
        async with get_client().live.sideband.connect(session_id=session_id) as conn:
            live.conn, live.session_id, live.muted = conn, session_id, False
            live.last_activity = time.monotonic()
            broadcast()
            async for event in conn:
                await handle_event(conn, event)
                if event.type == "session.closed":
                    break
    except Exception as exc:  # the log is the only place a dropped sideband shows up
        await log_event("error", {"stage": "sideband", "message": repr(exc)})
    finally:
        live.conn, live.session_id = None, None
        live.pending.clear()
        live.steps.clear()
        broadcast()


async def handle_event(conn: Any, event: Any) -> None:
    kind = event.type
    if kind == "session.input_audio.append":
        raw = base64.b64decode(event.audio)
        samples = memoryview(raw[: len(raw) - len(raw) % 2]).cast("h")
        if samples and max(max(samples), -min(samples)) >= VOICE_PEAK:
            live.last_voice = time.time()
            live.last_activity = time.monotonic()
        return
    if kind == "session.output_audio.delta":
        return
    await log_event("in", json.loads(event.to_json()))

    if kind == "response.event":
        await handle_response_event(conn, event.delegation_id or "", event.event)
    elif kind == "session.output_transcript.delta":
        for key in list(live.reply_timed):
            live.reply_timed.discard(key)
            await log_event("latency", {"type": "app.reply", "delegation_id": key, "voice_end_to_reply_ms": since_voice()})
    elif kind == "session.input_audio.muted":
        live.muted = True
        broadcast()
    elif kind == "session.input_audio.unmuted":
        live.muted = False
        broadcast()
    elif kind == "error":
        broadcast({"error": getattr(getattr(event, "error", None), "message", "error")})


def since_voice() -> int | None:
    return round((time.time() - live.last_voice) * 1000) if live.last_voice else None


async def handle_response_event(conn: Any, delegation_id: str, nested: dict) -> None:
    kind = nested.get("type")
    if kind == "response.output_item.done":
        item = nested.get("item") or {}
        if item.get("type") == "function_call":
            task = asyncio.create_task(run_call(conn, delegation_id, item, since_voice()))
            live.pending.setdefault(delegation_id, []).append(task)
    elif kind in {"response.completed", "response.incomplete", "response.failed"}:
        tasks = live.pending.pop(delegation_id, [])
        if tasks:
            asyncio.create_task(continue_backend(conn, tasks))
        else:
            live.steps.pop(delegation_id, None)


async def run_call(conn: Any, delegation_id: str, item: dict, voice_gap_ms: int | None) -> None:
    assert desktop
    name = item.get("name", "")
    if delegation_id not in live.steps:
        desktop.begin_request()
    live.steps[delegation_id] = live.steps.get(delegation_id, 0) + 1
    if live.steps[delegation_id] > MAX_STEPS:
        result, tool_ms = {"error": f"Stopped after {MAX_STEPS} steps. Tell the user what is left."}, 0.0
    else:
        result, tool_ms = await desktop.dispatch(name, item.get("arguments") or "{}")
    live.last_tool = name
    live.last_activity = time.monotonic()
    live.reply_timed.add(delegation_id)
    broadcast()
    await log_event(
        "latency",
        {
            "type": "app.tool",
            "delegation_id": delegation_id,
            "tool": name,
            "arguments": item.get("arguments"),
            "result": result,
            "voice_end_to_call_ms": voice_gap_ms,
            "tool_ms": round(tool_ms),
        },
    )
    output = {"type": "function_call_output", "call_id": item["call_id"], "output": json.dumps(result)}
    await conn.response.item.create(item=output)
    await log_event("out", {"type": "response.item.create", "item": output})


async def continue_backend(conn: Any, tasks: list[asyncio.Task]) -> None:
    """Every result has to be in before the backend may continue."""
    await asyncio.gather(*tasks, return_exceptions=True)
    await conn.response.create()
    await log_event("out", {"type": "response.create"})


async def set_muted(muted: bool) -> None:
    if not live.conn:
        return
    if muted:
        await live.conn.session.input_audio.mute(event_id="mute")
    else:
        await live.conn.session.input_audio.unmute(event_id="unmute")
    live.muted = muted  # the page switches its mic track on this. The API ack confirms it later.
    broadcast()
    await log_event("out", {"type": "session.input_audio.mute" if muted else "session.input_audio.unmute"})


async def close_session() -> None:
    if live.conn:
        with suppress(Exception):
            await live.conn.session.close()
        await log_event("out", {"type": "session.close"})


async def idle_watch() -> None:
    while True:
        await asyncio.sleep(15)
        if live.connected and time.monotonic() - live.last_activity > IDLE_MINUTES * 60:
            await log_event("app", {"type": "app.idle_close", "idle_minutes": IDLE_MINUTES})
            await close_session()


# ---------------------------------------------------------------- global mute key


def start_mute_key(loop: asyncio.AbstractEventLoop) -> Any:
    """Tap Right Option anywhere to toggle mute, or to reconnect when the session is closed.

    Needs Input Monitoring for the terminal. Without it the key does nothing and the page button still works.
    """
    from pynput import keyboard

    pressed_at = 0.0
    other_key = False

    def on_press(key: Any) -> None:
        nonlocal pressed_at, other_key
        if key == keyboard.Key.alt_r:
            pressed_at, other_key = time.monotonic(), False
        else:
            other_key = True

    def on_release(key: Any) -> None:
        if key != keyboard.Key.alt_r or other_key or time.monotonic() - pressed_at > 0.4:
            return
        if live.connected:
            asyncio.run_coroutine_threadsafe(set_muted(not live.muted), loop)
        else:
            loop.call_soon_threadsafe(broadcast, {"action": "connect"})

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


# ---------------------------------------------------------------- http


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global desktop
    async with Desktop() as desktop:
        watcher = asyncio.create_task(idle_watch())
        listener = None
        if GLOBAL_MUTE_KEY:
            with suppress(Exception):
                listener = start_mute_key(asyncio.get_running_loop())
        try:
            yield
        finally:
            watcher.cancel()
            if listener:
                listener.stop()
            await close_session()
            if live.task:
                with suppress(asyncio.TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(live.task, timeout=5)


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/session")
async def create_session(request: Request) -> JSONResponse:
    sdp = (await request.json()).get("sdp")
    if not isinstance(sdp, str) or not sdp.strip():
        raise HTTPException(400, "An SDP offer is required")
    if live.connected:
        raise HTTPException(409, "A session is already running")
    try:
        result = await get_client().live.create(session=session_config(), transport={"type": "webrtc", "sdp": sdp})
    except APIError as err:
        await log_event("error", {"stage": "create", "message": str(err)})
        raise HTTPException(502, str(err)) from err
    live.task = asyncio.create_task(sideband_loop(result.session.id))
    await log_event("app", {"type": "app.session_created", "session_id": result.session.id, "backend": BACKEND_MODEL})
    return JSONResponse(status_code=201, content=json.loads(result.model_dump_json()))


@app.post("/api/mute")
async def mute(request: Request) -> dict:
    wanted = (await request.json()).get("muted")
    await set_muted((not live.muted) if wanted is None else bool(wanted))
    return live.public()


@app.post("/api/say")
async def say(request: Request) -> dict:
    """Send a typed request straight to the backend. OpenAI's documented typed-input path."""
    text = str((await request.json()).get("text") or "").strip()
    if not live.conn:
        raise HTTPException(409, "Not connected")
    if not text:
        raise HTTPException(400, "text is required")
    item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
    await live.conn.response.item.create(item=item)
    await live.conn.response.create()
    await log_event("out", {"type": "response.item.create", "item": item})
    return {"ok": True}


@app.post("/api/stop")
async def stop() -> dict:
    await close_session()
    return live.public()


@app.get("/api/events")
async def events() -> StreamingResponse:
    queue: asyncio.Queue = asyncio.Queue()
    subscribers.add(queue)

    async def stream() -> AsyncIterator[str]:
        try:
            yield f"data: {json.dumps(live.public())}\n\n"
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {json.dumps(message)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            subscribers.discard(queue)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

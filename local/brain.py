"""The brain: one fast cloud model picks the tool. Default is qwen-3.8-27b on Cerebras.

Any OpenAI-compatible endpoint works (Cerebras, Groq, LM Studio), set by LLM_BASE_URL,
LLM_API_KEY and LLM_MODEL. Thinking is switched off with reasoning_effort "none", which
Cerebras, Groq and LM Studio all accept for Qwen 3.8.

The safe lane lives here too. The app acts on a guess that you stopped talking, so:
  harmless actions (open or switch app, switch tab, new tab, scroll, look) run at once;
  anything that could lose work (close, quit, type, click, other shortcuts) waits until the
  silence has lasted long enough that the sentence is really over.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from openai import AsyncOpenAI

from server.desktop import TOOLS, Desktop
from server.prompts import backend_instructions

MAX_STEPS = 6
OBSERVE = {"find_elements", "get_desktop_context"}  # their results are for the model, so it gets another turn
ALWAYS_SAFE = {"open_app", "switch_to_app", "scroll", *OBSERVE}
SAFE_HOTKEYS = {
    frozenset(keys)
    for keys in (
        ("cmd", "t"), ("cmd", "n"), ("cmd", "l"), ("cmd", "f"), ("cmd", "m"), ("cmd", "h"), ("cmd", "`"),
        ("ctrl", "cmd", "f"), ("cmd", "shift", "t"), ("ctrl", "tab"), ("ctrl", "shift", "tab"),
        ("cmd", "option", "left"), ("cmd", "option", "right"), ("cmd", "="), ("cmd", "-"), ("cmd", "0"),
        *(("cmd", str(n)) for n in range(1, 10)),
    )
}
ALIASES = {"command": "cmd", "control": "ctrl", "alt": "option", "opt": "option", "plus": "=", "minus": "-"}

LOCAL_NOTE = """
The request below comes from live speech recognition. It can hold small mistakes, and it can be cut off in the middle of a sentence.
If it is clearly unfinished ("can you", "open the"), or it is not a request to you at all, call no tool and answer with the single word WAIT.
Nothing you write is spoken. After acting, answer with two or three words.
"""

CHAT_TOOLS = [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters", "strict")}} for t in TOOLS]


def is_safe(name: str, args: dict) -> bool:
    """True when running this on half a sentence would cost the user nothing."""
    if name in ALWAYS_SAFE:
        return True
    if name == "hotkey":
        keys = frozenset(ALIASES.get(str(k).lower(), str(k).lower()) for k in args.get("keys") or [])
        return keys in SAFE_HOTKEYS
    return False


def clean_args(raw: str) -> dict:
    """Some servers write the string "null" for an empty optional field."""
    args = json.loads(raw or "{}")
    return {k: (None if v in ("null", "None", "") else v) for k, v in args.items()}


@dataclass
class Step:
    tool: str
    args: dict
    result: dict
    safe: bool
    llm_ms: float
    wait_ms: float
    tool_ms: float


@dataclass
class Outcome:
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    cancelled: bool = False
    llm_ms_first: float = 0.0


Gate = Callable[[bool], Awaitable[bool]]  # gate(is_safe) -> may this action run now?


class Brain:
    def __init__(self, desktop: Desktop, installed_apps: list[str]) -> None:
        self.desktop = desktop
        self.model = os.getenv("LLM_MODEL", "qwen-3.8-27b")
        self.client = AsyncOpenAI(
            base_url=os.getenv("LLM_BASE_URL", "https://api.cerebras.ai/v1"),
            api_key=os.getenv("LLM_API_KEY") or "missing",
            max_retries=0,
            timeout=30,
        )
        self.system = backend_instructions(installed_apps) + LOCAL_NOTE
        # The last two finished requests, as the real messages (tool call, tool result), so that
        # "now close it" makes sense. A text summary here teaches the model to answer with text
        # instead of calling the tool: seen in the first test run.
        self.history: list[list[dict]] = []

    async def warm_up(self) -> float:
        """Opens the connection and lets the host cache the long prompt. Returns ms."""
        started = time.perf_counter()
        await self._ask([{"role": "user", "content": "Are you there?"}])
        return (time.perf_counter() - started) * 1000

    async def _ask(self, turn: list[dict]):
        return await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": self.system}, *(m for past in self.history for m in past), *turn],
            tools=CHAT_TOOLS,
            tool_choice="auto",
            parallel_tool_calls=True,
            temperature=0,
            max_completion_tokens=300,
            extra_body={"reasoning_effort": "none"},
        )

    async def handle(self, text: str, gate: Gate) -> Outcome:
        outcome = Outcome()
        turn: list[dict] = [{"role": "user", "content": text}]
        for _ in range(MAX_STEPS):
            started = time.perf_counter()
            message = (await self._ask(turn)).choices[0].message
            llm_ms = (time.perf_counter() - started) * 1000
            outcome.llm_ms_first = outcome.llm_ms_first or llm_ms
            calls = message.tool_calls or []
            if not calls:
                outcome.answer = (message.content or "").strip()
                break
            turn.append({"role": "assistant", "content": message.content or "", "tool_calls": [c.model_dump() for c in calls]})
            again = False
            for call in calls:
                name, args = call.function.name, clean_args(call.function.arguments)
                safe = is_safe(name, args)
                waited = time.perf_counter()
                if not await gate(safe):
                    outcome.cancelled = True
                    return outcome
                wait_ms = (time.perf_counter() - waited) * 1000
                result, tool_ms = await self.desktop.dispatch(name, args)
                outcome.steps.append(Step(name, args, result, safe, llm_ms, wait_ms, tool_ms))
                turn.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
                again = again or name in OBSERVE or "error" in result or "refused" in result
            if not again:
                break
        if outcome.steps and not outcome.cancelled:
            if turn[-1]["role"] == "tool":
                turn.append({"role": "assistant", "content": outcome.answer or "Done."})
            self.history = (self.history + [turn])[-2:]
        return outcome

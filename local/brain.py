"""The brain: one fast cloud model picks the tool. Default is qwen-3.8-27b on Cerebras.

Any OpenAI-compatible endpoint works (Cerebras, Groq, LM Studio), set by LLM_BASE_URL,
LLM_API_KEY and LLM_MODEL. LLM_REASONING_EFFORT is "low" by default: one short sentence of
thinking. On Cerebras that costs about 20 ms, and with "none" the model wrote "Opened Chrome."
without calling open_app for 7 of 12 test sentences. Set it to "none" for a host that is slow
at writing tokens.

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

from openai import AsyncOpenAI, BadRequestError

from server.desktop import TOOLS, Desktop
from server.prompts import backend_instructions

MAX_STEPS = 6
OBSERVE = {"find_elements", "get_desktop_context", "get_dock"}  # they only look, so they are always safe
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
If it is clearly unfinished ("can you", "open the"), or it is not a request to you at all, call the wait tool.
You can only change anything by calling a tool. Words alone do nothing, so never write that something was opened, closed or done unless a tool result shows it.
A close or quit that does not fit the rest of the sentence was probably misheard ("Close LMS. Click the update button" was "In LM Studio, click the update button"). Skip the close or quit and do the rest.
After every tool result you get another turn. Go on if the request has more steps. Never send the same call twice.
When the request is done and the results show that it worked, answer with the single word OK and nothing else: do not describe what you did. Only when something failed, or you must ask, answer with one short sentence: it is spoken aloud.
"""

# The first turn must call a tool, so that a text-only "Opened Chrome." cannot happen even with
# thinking off.
# wait is the way out for half sentences and for speech that is not meant for the Mac.
WAIT = "wait"
WAIT_TOOL = {"type": "function", "function": {
    "name": WAIT,
    "description": "Call this when the request is clearly unfinished or is not a request to you at all. Does nothing.",
    "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    "strict": True,
}}

CHAT_TOOLS = [*({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters", "strict")}} for t in TOOLS), WAIT_TOOL]


def is_safe(name: str, args: dict) -> bool:
    """True when running this on half a sentence would cost the user nothing."""
    if name in ALWAYS_SAFE:
        return True
    if name == "hotkey":
        keys = frozenset(ALIASES.get(str(k).lower(), str(k).lower()) for k in args.get("keys") or [])
        return keys in SAFE_HOTKEYS
    return False


def thinking(message) -> str:
    """The reasoning text. It is outside the OpenAI schema: "reasoning" on Cerebras and Groq."""
    extra = getattr(message, "model_extra", None) or {}
    return (extra.get("reasoning") or extra.get("reasoning_content") or "").strip()


def clean_args(raw: str) -> dict:
    """Some servers write the string "null" for an empty optional field, and "false" for a boolean."""
    words = {"null": None, "None": None, "": None, "true": True, "false": False}
    args = json.loads(raw or "{}")
    return {k: (words[v] if isinstance(v, str) and v in words else v) for k, v in args.items()}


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
    reasoning: list[str] = field(default_factory=list)  # one entry per model call, for the run log


Gate = Callable[[bool], Awaitable[bool]]  # gate(is_safe) -> may this action run now?


class Brain:
    def __init__(self, desktop: Desktop, installed_apps: list[str]) -> None:
        self.desktop = desktop
        self.model = os.getenv("LLM_MODEL", "qwen-3.8-27b")
        self.effort = os.getenv("LLM_REASONING_EFFORT", "low")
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

    async def _ask(self, turn: list[dict], must_call: bool | None = None):
        if must_call is None:
            must_call = turn[-1]["role"] == "user"
        try:
            return await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system}, *(m for past in self.history for m in past), *turn],
                tools=CHAT_TOOLS,
                tool_choice="required" if must_call else "auto",
                parallel_tool_calls=True,
                temperature=0,
                max_completion_tokens=600,  # the thinking counts too
                extra_body={"reasoning_effort": self.effort},
            )
        except BadRequestError as err:
            # Cerebras answers 400 "Failed to generate tool call but tool_choice = 'required'" when the
            # model insists on text ("no no, it's not that one"). Let it say so.
            if must_call and "tool" in str(err).lower():
                return await self._ask(turn, must_call=False)
            raise

    async def handle(self, text: str, gate: Gate) -> Outcome:
        outcome = Outcome()
        turn: list[dict] = [{"role": "user", "content": text}]
        for _ in range(MAX_STEPS):
            started = time.perf_counter()
            message = (await self._ask(turn)).choices[0].message
            llm_ms = (time.perf_counter() - started) * 1000
            outcome.llm_ms_first = outcome.llm_ms_first or llm_ms
            outcome.reasoning.append(thinking(message))
            calls = message.tool_calls or []
            if not calls or any(c.function.name == WAIT for c in calls):
                outcome.answer = "WAIT" if calls else (message.content or "").strip()
                if not calls:
                    turn.append({"role": "assistant", "content": outcome.answer or "OK"})
                break
            turn.append({"role": "assistant", "content": message.content or "", "tool_calls": [c.model_dump() for c in calls]})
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
            # The model always sees the results and gets another turn: it is how a hotkey that changed
            # nothing gets reported, and how "quit it, then open Notes" gets its second step. The
            # action has already run by then, so this costs the user no waiting.
        if outcome.steps and not outcome.cancelled:
            if turn[-1]["role"] == "tool":
                turn.append({"role": "assistant", "content": "I stopped after too many steps."})
            self.history = (self.history + [turn])[-2:]
        return outcome

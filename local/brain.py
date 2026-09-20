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

import asyncio
import json
import os
import re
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
LOCAL MODE: These response rules replace the shared spoken-confirmation rule above.
The request comes from live speech recognition; it can contain mistakes or be unfinished.
If clearly unfinished or not addressed to you, call wait. For an ambiguous complete request, call finish with kind clarification and a short question, WITHOUT changing the desktop.
Use finish to end EVERY request, never plain text. kind action ends an action request; its message is not spoken. kind information answers an actual question (weather, what is open), and is spoken. kind clarification asks for missing information. kind failure reports a failure. These are reply purposes, not proof of success: the controller derives execution status from tool results.
Do not label an action acknowledgment as information. Do not hide a refusal or failure with kind action. For an unverified click, inspect relevant controls; if still uncertain use clarification or failure instead of claiming success.
If a close or quit conflicts with the rest of a likely misheard sentence, clarify before executing it.
After each tool result, continue if the request has more steps. Never repeat the same call unchanged in one request. Old history is context, not current UI state; all click IDs expire at a new request.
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

FINISH = "finish"
FINISH_TOOL = {"type": "function", "function": {
    "name": FINISH,
    "description": "End the request without a desktop action. Use clarification BEFORE acting on an ambiguous request. Information is only an answer to a question, never an action acknowledgment.",
    "parameters": {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["action", "information", "clarification", "failure"]},
        "message": {"type": "string", "description": "One short answer/question for spoken kinds; empty for action."},
    }, "required": ["kind", "message"], "additionalProperties": False},
    "strict": True,
}}
CHAT_TOOLS = [*({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters", "strict")}} for t in TOOLS), WAIT_TOOL, FINISH_TOOL]


def policy_error(text: str, name: str, args: dict) -> str | None:
    """Conservative guards for the observed English tab/media failure modes."""
    request = text.casefold().split("\n(already done", 1)[0]
    explicit_existing = bool(re.search(r"\bexisting\b", request))
    navigation = bool(re.search(r"\b(?:https?://|[\w-]+\.(?:com|org|net|io)\b)", request)) or bool(re.search(r"\b(navigate|go)\b.*\b(this|current) tab\b", request))
    named_tab = bool(re.search(r"\btab\b", request)) and (explicit_existing or
                (not navigation and not re.search(r"\b(new|another|duplicate)\b", request)))
    keys = {ALIASES.get(str(k).lower(), str(k).lower()) for k in args.get("keys", [])}
    if named_tab and ((name == "open_app" and args.get("url")) or
                      (name == "hotkey" and keys == {"cmd", "t"})):
        return "Resolve the existing tab with select_tab; do not create a page for this request. Ask if unclear."
    if re.search(r"\bplay\b.*\b(video|media)\b", request) and not re.search(r"\b(press|key|space|shortcut)\b", request):
        if name in {"press_key", "hotkey", "click_element"}:
            return "Use play_media to identify a playback control; do not guess a keyboard shortcut or click."
    return None


def requests_information(text: str) -> bool:
    """Recognize explicit English questions/read requests, including combined action+question turns.

    This is a speech-output guard, not a general intent parser. A bare action must not
    become a spoken confirmation merely because the model labels it information.
    """
    text = text.casefold().split("\n(already done", 1)[0]
    return bool(re.search(r"\b(what|how|where|when|which|who|why|tell me|read|describe|explain)\b", text)
                or re.match(r"\s*(?:okay[, ]+|ok[, ]+)?(?:is|are|does|do|did|was|were)\b", text))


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
    status: str = "incomplete"
    reply_kind: str = "none"
    first_tool_at: float | None = None
    last_tool_at: float | None = None
    verified_at: float | None = None
    model_error: bool = False
    information_requested: bool = True

    @property
    def should_speak(self) -> bool:
        return not self.cancelled and self.reply_kind in {"information", "clarification", "failure"} and bool(self.answer)

    def finish(self, kind: str, message: str) -> None:
        if kind not in {"action", "information", "clarification", "failure"} or (kind != "action" and not message.strip()):
            kind, message = "failure", "I couldn't interpret the response. Please try again."
        last = self.steps[-1].result if self.steps else {}
        # A later observation must not erase a refused/failed action earlier in this request.
        failures = [s.result.get("error") or s.result.get("refused") for s in self.steps if s.tool not in OBSERVE]
        failed = next((error for error in failures if error), None) or last.get("error") or last.get("refused")
        if failed and kind != "clarification":
            kind, message = "failure", str(failed)
        if last.get("needs_clarification"):
            kind, message = "clarification", str(last["needs_clarification"])
        mutations = [s for s in self.steps if s.tool not in OBSERVE]
        if kind == "information" and not self.information_requested:
            # This was an action request, not a request to hear an answer.
            kind, message = "action", ""
        if kind == "action" and not mutations:
            kind, message = "failure", "No action was performed. Please clarify what you want me to do."
        self.reply_kind = kind
        self.answer = "" if kind == "action" else message.strip()
        if kind == "action":
            self.status = "completed" if all(s.result.get("verified") is True for s in mutations) else "unverified"
        else:
            self.status = {"information": "answered", "clarification": "needs_clarification", "failure": "failed"}[kind]
        if self.status == "completed":
            self.verified_at = self.last_tool_at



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
        # Recent requests, including clarification-only exchanges, as actual messages so that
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
            must_call = True
        try:
            return await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system}, *(m for past in self.history for m in past), *turn],
                tools=CHAT_TOOLS,
                tool_choice="required" if must_call else "auto",
                parallel_tool_calls=False,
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
        outcome = Outcome(information_requested=requests_information(text))
        self.desktop.begin_request()
        turn: list[dict] = [{"role": "user", "content": text}]
        seen: set[str] = set()
        for _ in range(MAX_STEPS):
            started = time.perf_counter()
            try:
                message = (await self._ask(turn)).choices[0].message
            except asyncio.CancelledError:
                outcome.cancelled, outcome.status = True, "cancelled"
                break
            except Exception:
                outcome.model_error = True
                outcome.finish("failure", "The model request failed. Please try again.")
                break
            llm_ms = (time.perf_counter() - started) * 1000
            outcome.llm_ms_first = outcome.llm_ms_first or llm_ms
            outcome.reasoning.append(thinking(message))
            calls = message.tool_calls or []
            if not calls:
                # Do not classify arbitrary prose as success or an informational answer.
                turn.append({"role": "assistant", "content": message.content or ""})
                turn.append({"role": "user", "content": "Use finish with an explicit reply kind, or wait. Do not repeat desktop actions."})
                continue
            if any(c.function.name == WAIT for c in calls):
                if outcome.steps:
                    outcome.finish("clarification", "I stopped after partial work. What should I do next?")
                else:
                    outcome.answer, outcome.status = "WAIT", "incomplete"
                break
            # A terminal reply mixed with mutations must never authorize those mutations.
            if len(calls) != 1:
                outcome.finish("failure", "I couldn't safely interpret multiple simultaneous actions. Please try again.")
                break
            call = calls[0]
            name = call.function.name
            try:
                args = clean_args(call.function.arguments)
            except (ValueError, TypeError):
                outcome.finish("failure", "I couldn't interpret the tool arguments. Please try again.")
                break
            turn.append({"role": "assistant", "content": message.content or "", "tool_calls": [call.model_dump()]})
            if name == FINISH:
                outcome.finish(args.get("kind", ""), args.get("message") or "")
                turn.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps({"status": outcome.status, "reply_kind": outcome.reply_kind, "message": outcome.answer})})
                break
            signature = name + json.dumps(args, sort_keys=True)
            error = policy_error(text, name, args)
            if signature in seen and name not in OBSERVE:
                error = "That action was already attempted. Inspect the current state or ask; do not repeat it."
            seen.add(signature)
            safe = is_safe(name, args)
            waited = time.perf_counter()
            if not await gate(safe):
                outcome.cancelled, outcome.status = True, "cancelled"
                turn.append({"role": "tool", "tool_call_id": call.id, "content": '{"cancelled": true}'})
                break
            wait_ms = (time.perf_counter() - waited) * 1000
            outcome.first_tool_at = outcome.first_tool_at or time.monotonic()
            result, tool_ms = ({"error": error}, 0.0) if error else await self.desktop.dispatch(name, args)
            outcome.last_tool_at = time.monotonic()
            outcome.steps.append(Step(name, args, result, safe, llm_ms, wait_ms, tool_ms))
            turn.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
            if result.get("needs_clarification"):
                # Do not let another model round trip turn ambiguous candidates into a guess.
                outcome.finish("clarification", str(result["needs_clarification"]))
                break
        else:
            outcome.finish("failure", "I stopped after too many steps. Please clarify what is still needed.")
        if outcome.answer != "WAIT":
            # Keep clarification-only turns and actual tool evidence, including interrupted partial work.
            turn.append({"role": "assistant", "content": json.dumps({"status": outcome.status, "reply_kind": outcome.reply_kind, "message": outcome.answer})})
            self.history = (self.history + [turn])[-4:]
        return outcome

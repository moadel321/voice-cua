"""Tests for the local (no GPT-Live) version: when it decides you stopped talking, and which
actions may run on that guess. No microphone, model or desktop involved (the brain tests use fakes).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from local.brain import Brain, clean_args, is_safe
from local.ears import CHUNK_MS, Endpointer

CHUNK = b"\0" * 1024


def feed(ep: Endpointer, pattern: str, start: float = 0.0) -> list[str]:
    """pattern: 's' = a 32 ms chunk with speech, '.' = one without. Returns the event kinds in order."""
    kinds = []
    for i, mark in enumerate(pattern):
        for event in ep.feed(0.9 if mark == "s" else 0.05, CHUNK, now=start + i * CHUNK_MS / 1000):
            kinds.append(event.kind)
    return kinds


def chunks(ms: int) -> int:
    return int(ms / CHUNK_MS) + 1


def test_a_finished_sentence_pauses_then_settles():
    ep = Endpointer(fast_ms=300, safe_ms=700)
    assert feed(ep, "s" * 20 + "." * chunks(700)) == ["start", "pause", "settled"]


def test_work_starts_at_the_fast_timer_not_the_slow_one():
    # The speed of this whole version comes from starting the model call after 300 ms of
    # silence instead of waiting for certainty.
    ep = Endpointer(fast_ms=300, safe_ms=700)
    assert feed(ep, "s" * 20 + "." * chunks(300)) == ["start", "pause"]


def test_a_thinking_pause_in_mid_sentence_is_reported_as_resumed():
    # "Close this window ... in Safari": whatever waits at the gate must be dropped.
    ep = Endpointer(fast_ms=300, safe_ms=700)
    kinds = feed(ep, "s" * 20 + "." * chunks(400) + "s" * 10 + "." * chunks(700))
    assert kinds == ["start", "pause", "resumed", "pause", "settled"]


def test_a_click_or_cough_does_not_start_an_utterance():
    ep = Endpointer(start_chunks=3)
    assert feed(ep, "." * 10 + "s" * 2 + "." * 40) == []


def test_the_first_word_is_not_clipped():
    # Speech is only confirmed after three chunks, so the audio has to reach back before that.
    ep = Endpointer(start_chunks=3, pre_roll_ms=300)
    events = []
    for i, mark in enumerate("." * 5 + "s" * 5 + "." * chunks(300)):
        events += ep.feed(0.9 if mark == "s" else 0.05, bytes([i]) * 1024, now=i * CHUNK_MS / 1000)
    pause = next(e for e in events if e.kind == "pause")
    assert pause.audio[:1024] == bytes([0]) * 1024  # starts with the silence before the first speech chunk


def test_speech_end_is_the_last_chunk_with_speech_not_the_moment_of_the_pause():
    # Every latency number in this app is measured from here.
    ep = Endpointer(fast_ms=300, safe_ms=700)
    events = []
    for i, mark in enumerate("s" * 10 + "." * chunks(300)):
        events += ep.feed(0.9 if mark == "s" else 0.05, CHUNK, now=i * CHUNK_MS / 1000)
    pause = next(e for e in events if e.kind == "pause")
    assert abs(pause.speech_end - 9 * CHUNK_MS / 1000) < 1e-9


def test_harmless_actions_run_at_once():
    assert is_safe("open_app", {"name": "Google Chrome", "url": None})
    assert is_safe("switch_to_app", {"name": "Finder"})
    assert is_safe("scroll", {"direction": "down", "pages": 1, "app": None})
    assert is_safe("hotkey", {"keys": ["cmd", "3"], "app": "Google Chrome"})
    assert is_safe("hotkey", {"keys": ["Command", "T"], "app": None})  # models vary the spelling


def test_anything_that_can_lose_work_waits_for_real_silence():
    # Acting on half a sentence must never close, quit, type or click.
    assert not is_safe("hotkey", {"keys": ["cmd", "w"], "app": None})
    assert not is_safe("hotkey", {"keys": ["cmd", "q"], "app": "Safari"})
    assert not is_safe("hotkey", {"keys": ["cmd", "shift", "w"], "app": None})  # a superset of a risky one is still risky
    assert not is_safe("type_text", {"text": "hello", "app": None})
    assert not is_safe("press_key", {"key": "return", "app": None})
    assert not is_safe("click_element", {"id": 4, "double": None})
    assert not is_safe("menu", {"path": ["File", "Close Window"], "app": None})
    assert not is_safe("a_tool_added_later", {})


def test_the_string_null_from_some_servers_becomes_a_real_empty_value():
    # LM Studio sent "app": "null" and "url": "". As text those would be looked up as app names.
    assert clean_args('{"keys": ["cmd", "w"], "app": "null"}') == {"keys": ["cmd", "w"], "app": None}
    assert clean_args('{"name": "Google Chrome", "url": ""}') == {"name": "Google Chrome", "url": None}
    assert clean_args("") == {}
    # Cerebras sent "double": "false". As text that is true, and every click became a double click.
    assert clean_args('{"id": 3, "double": "false"}') == {"id": 3, "double": False}


class FakeModel:
    """Stands in for the chat endpoint: answers each request with the next scripted message."""

    def __init__(self, *messages) -> None:
        self.messages, self.requests = list(messages), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=self.messages.pop(0))])


class FakeDesktop:
    def __init__(self) -> None:
        self.ran: list[str] = []

    def begin_request(self):
        pass

    async def dispatch(self, name, args):
        self.ran.append(name)
        return {"ok": True, "verified": True}, 0.0


def call(name: str, arguments: str = "{}"):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(id="c1", function=function, model_dump=lambda: {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}})


def finished(kind: str, message: str = ""):
    return SimpleNamespace(content="", tool_calls=[call("finish", json.dumps({"kind": kind, "message": message}))])


def ask(brain: Brain, text: str):
    async def gate(safe: bool) -> bool:
        return True

    return asyncio.run(brain.handle(text, gate))


def test_a_request_ends_with_a_structured_reply():
    # With "auto" the model wrote "Opened Chrome." and called nothing.
    desktop = FakeDesktop()
    brain = Brain(desktop, ["Google Chrome"])  # type: ignore[arg-type]
    brain.client = FakeModel(
        SimpleNamespace(content="", tool_calls=[call("find_elements", '{"query": "Send", "role": null, "app": null}')]),
        finished("failure", "Not found."),
    )
    outcome = ask(brain, "Click the Send button")
    assert [r["tool_choice"] for r in brain.client.requests] == ["required", "required"]
    assert desktop.ran == ["find_elements"] and outcome.answer == "Not found."


def test_half_a_sentence_runs_nothing_and_leaves_no_history():
    desktop = FakeDesktop()
    brain = Brain(desktop, ["Google Chrome"])  # type: ignore[arg-type]
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("wait"), call("hotkey", '{"keys": ["cmd", "w"], "app": null}')]))
    outcome = ask(brain, "Open the")
    assert desktop.ran == [] and outcome.answer == "WAIT" and brain.history == []


def test_a_launch_writes_one_readable_file_with_the_whole_chain(tmp_path):
    from local.runlog import RunLog

    log = RunLog(tmp_path, {"model": "fake"})
    base = {"ts": 0.0, "already_done": [], "silence_before_work_ms": 300, "stt_ms": 50, "cancelled": False}
    step = {"tool": "hotkey", "args": {"keys": ["cmd", "w"]}, "result": {"ok": True}, "safe": False, "llm_ms": 400, "wait_ms": 120, "tool_ms": 8}
    log.add({**base, "text": "Close this window.", "llm_ms": 400, "voice_end_to_action_ms": 870, "reasoning": ["Close means\ncmd+w."], "steps": [step], "answer": "", "no_action": ""})
    log.add({**base, "text": "Open the", "llm_ms": 380, "voice_end_to_action_ms": None, "reasoning": [""], "steps": [], "answer": "WAIT", "no_action": "unfinished"})
    log.close()
    text = log.path.read_text()
    assert len(list(tmp_path.iterdir())) == 1
    assert '## 1 ·' in text and '"Close this window."' in text and "**Thinking:** Close means cmd+w." in text
    assert '**Action:** `hotkey {"keys": ["cmd", "w"]}` (risky, waited 120 ms for silence' in text
    assert "**No action:** unfinished" in text and "| 50 ms | 300 ms | 380 ms | – |" in text
    assert "heard: 2, acted on: 1, no action: 1" in text and "median 870 ms" in text


def test_the_reasoning_of_every_model_call_is_kept_for_the_log():
    brain = Brain(FakeDesktop(), ["Google Chrome"])  # type: ignore[arg-type]
    brain.client = FakeModel(
        SimpleNamespace(content="", tool_calls=[call("scroll", '{"direction": "down"}')], model_extra={"reasoning": " Scroll it. "}),
        finished("action", ""),
    )
    assert ask(brain, "Scroll down").reasoning == ["Scroll it.", ""]


def test_the_model_sees_every_result_so_it_can_report_a_failure_or_take_the_next_step():
    # "Close LMS. Click the update button": it quit the app and stopped, and a cmd+w that changed
    # nothing was never reported, because the loop ended after the first action.
    desktop = FakeDesktop()
    brain = Brain(desktop, ["Notes"])  # type: ignore[arg-type]
    brain.client = FakeModel(
        SimpleNamespace(content="", tool_calls=[call("hotkey", '{"keys": ["cmd", "q"], "app": null}')]),
        SimpleNamespace(content="", tool_calls=[call("open_app", '{"name": "Notes", "url": null}')]),
        finished("action", ""),
    )
    outcome = ask(brain, "Quit this, then open Notes")
    assert desktop.ran == ["hotkey", "open_app"] and outcome.status == "completed" and not outcome.should_speak
    assert brain.client.requests[1]["messages"][-1]["role"] == "tool"
    assert json.loads(brain.history[-1][-1]["content"])["status"] == "completed"


def test_a_refused_forced_tool_call_is_asked_again_as_a_free_answer():
    # Cerebras: 400 "Failed to generate tool call but tool_choice = 'required'" for "no no, it's not that one".
    from openai import BadRequestError

    class Refusing(FakeModel):
        async def create(self, **request):
            if request["tool_choice"] == "required":
                self.requests.append(request)
                err = BadRequestError.__new__(BadRequestError)  # its own __init__ wants a real HTTP response
                Exception.__init__(err, "Failed to generate tool call but tool_choice = 'required'.")
                raise err
            return await super().create(**request)

    brain = Brain(FakeDesktop(), ["Notes"])  # type: ignore[arg-type]
    brain.client = Refusing(finished("clarification", "Which one did you mean?"))
    outcome = ask(brain, "no no, it's not that one")
    assert [r["tool_choice"] for r in brain.client.requests] == ["required", "auto"]
    assert outcome.answer == "Which one did you mean?" and not outcome.steps


def test_what_the_microphone_recorded_while_the_voice_spoke_is_thrown_away():
    # First live run with a voice: every spoken answer came back as the next request, because the
    # audio loop stands still during the speech and the microphone's chunks wait in the queue.
    from local.app import App

    class FakeVoice:
        async def say(self, sentence: str) -> str:
            app.queue.put_nowait(b"the voice itself")  # arrives while speaking
            return "fake"

    app = App.__new__(App)
    app.voice, app.runlog, app.speaking, app.heard_myself = FakeVoice(), None, False, False
    app.endpointer = SimpleNamespace(reset=lambda: None)

    async def scenario():
        app.queue = asyncio.Queue()
        await app.say("It didn't close.")

    asyncio.run(scenario())
    assert app.queue.empty() and app.heard_myself and not app.speaking

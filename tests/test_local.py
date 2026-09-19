"""Tests for the local (no GPT-Live) version: when it decides you stopped talking, and which
actions may run on that guess. No microphone, model or desktop involved.
"""

from __future__ import annotations

from local.brain import clean_args, is_safe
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

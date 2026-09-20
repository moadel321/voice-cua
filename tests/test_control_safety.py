"""Regression cases from the September 20 live run; no real desktop or model calls."""

import asyncio
import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from local.brain import Brain, Outcome, Step, policy_error
from server.desktop import Desktop, compact_elements
from tests.test_local import FakeDesktop, FakeModel, ask, call, finished


def control(index, label, role="AXButton", selected=False):
    return {"element_index": index, "element_token": f"token-{index}-{label}", "label": label,
            "role": role, "actions": ["AXPress"], "selected": selected,
            "parent_index": 0, "frame": {"x": 0, "y": 10, "w": 20, "h": 20}}


class Driver(Desktop):
    def __init__(self, trees, click_changes=True):
        with patch("server.desktop.shutil.which", return_value="/unused/cua-driver"):
            super().__init__()
        self.trees = copy.deepcopy(trees)
        self.windows = [{"pid": 1, "window_id": n, "app_name": "Google Chrome", "title": f"Window {n}",
                         "is_on_screen": True, "z_index": 10 - n,
                         "bounds": {"x": 0, "y": 0, "width": 800, "height": 600}} for n in trees]
        self.calls = []
        self.click_changes = click_changes

    async def _call(self, name, args):
        self.calls.append((name, args))
        if name == "list_windows":
            return {"windows": copy.deepcopy(self.windows)}
        if name == "get_window_state":
            return {"elements": copy.deepcopy(self.trees[args["window_id"]])}
        if name == "bring_to_front":
            for w in self.windows:
                w["z_index"] = 99 if w["window_id"] == args["window_id"] else 1
            return {"status": "activated"}
        if name == "click":
            rows = self.trees[args["window_id"]]
            for row in rows:
                hit = row["element_token"] == args.get("element_token")
                if self.click_changes and row["role"] == "AXRadioButton":
                    row["selected"] = hit
                if self.click_changes and hit and row["label"] == "Play":
                    row["label"] = "Pause"
            return {"ok": True}
        raise AssertionError(f"Unexpected driver call: {name}")


@pytest.mark.asyncio
async def test_codex_miss_does_not_authorize_unrelated_or_guessed_ids():
    d = Driver({1: [control(20, "Hacker News")]})
    result = await d.find_elements("codex")
    assert result["matches"] == [] and result["status"] == "not_found"
    assert "error" in await d.click_element(20)
    assert not any(name == "click" for name, _ in d.calls)


def test_unicode_queries_and_explicit_enumeration():
    rows = [control(1, "الطقس"), control(2, "Other")]
    assert [r["label"] for r in compact_elements(rows, "الطقس")] == ["الطقس"]
    assert compact_elements(rows, "القاهرة") == []
    assert compact_elements(rows, "!!!") == []
    assert len(compact_elements(rows, "")) == 2


@pytest.mark.asyncio
async def test_search_still_finds_a_dialog_in_another_window():
    d = Driver({1: [control(1, "Sidebar")], 2: [control(1, "Don’t Reopen")]})
    found = await d.find_elements("Don't Reopen")
    assert len(found["matches"]) == 1 and found["matches"][0]["window_id"] == 2
    await d.click_element(found["matches"][0]["id"])
    assert next(args for name, args in d.calls if name == "click")["window_id"] == 2


@pytest.mark.asyncio
async def test_handles_do_not_alias_after_new_lookup_or_request():
    d = Driver({1: [control(1, "Averages")]})
    old = (await d.find_elements("Averages"))["matches"][0]["id"]
    d.trees[1] = [control(1, "Delete")]
    new = (await d.find_elements("Delete"))["matches"][0]["id"]
    assert old != new and "error" in await d.click_element(old)
    newer = (await d.find_elements("Delete"))["matches"][0]["id"]
    d.begin_request()
    assert "error" in await d.click_element(newer)
    assert not any(name == "click" for name, _ in d.calls)


@pytest.mark.asyncio
async def test_refresh_rejects_changed_target_but_uses_fresh_token_for_same_control():
    d = Driver({1: [control(1, "Averages")]})
    handle = (await d.find_elements("Averages"))["matches"][0]["id"]
    d.trees[1][0]["element_token"] = "fresh-token"
    result = await d.click_element(handle)
    assert next(args for name, args in d.calls if name == "click")["element_token"] == "fresh-token"
    assert result["accepted"] and not result["verified"]
    handle = (await d.find_elements("Averages"))["matches"][0]["id"]
    d.trees[1] = [control(1, "Delete")]
    assert "error" in await d.click_element(handle)


@pytest.mark.asyncio
async def test_existing_tab_ambiguity_across_windows_never_clicks_or_navigates():
    d = Driver({1: [control(7, "Video - YouTube", "AXRadioButton")],
                2: [control(15, "YouTube", "AXRadioButton", True)]})
    result = await d.select_tab("YouTube")
    assert len(result["matches"]) == 2 and "needs_clarification" in result
    assert not any(name in {"click", "launch_app"} for name, _ in d.calls)


@pytest.mark.asyncio
async def test_existing_tab_in_other_window_is_selected_and_verified():
    d = Driver({1: [control(1, "News", "AXRadioButton", True)],
                2: [control(1, "YouTube", "AXRadioButton")]})
    result = await d.select_tab("YouTube")
    assert result["verified"] and result["verification"] == "tab_selected"
    assert next(args for name, args in d.calls if name == "click")["window_id"] == 2


@pytest.mark.asyncio
async def test_selected_tab_needs_no_second_click_and_missing_tab_never_creates():
    d = Driver({1: [control(1, "YouTube", "AXRadioButton", True)]})
    assert (await d.select_tab("YouTube"))["already_selected"]
    assert "needs_clarification" in await d.select_tab("Missing")
    assert not any(name in {"click", "launch_app"} for name, _ in d.calls)


@pytest.mark.asyncio
async def test_click_delivery_without_tab_selection_is_not_verified_success():
    d = Driver({1: [control(1, "YouTube", "AXRadioButton")]}, click_changes=False)
    result = await d.select_tab("YouTube")
    assert result["accepted"] and result["verified"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [[], [control(1, "Play Store")], [control(1, "Play", "AXTextField")],
                                 [control(1, "Play"), control(2, "Play")]])
async def test_unknown_or_ambiguous_media_never_receives_space_or_a_click(rows):
    d = Driver({1: rows})
    assert "needs_clarification" in await d.play_media()
    assert not any(name in {"click", "press_key", "hotkey"} for name, _ in d.calls)


@pytest.mark.asyncio
async def test_playback_uses_explicit_control_and_does_not_pause_playing_media():
    d = Driver({1: [control(1, "Play")]})
    assert (await d.play_media())["verified"]
    assert (await d.play_media())["already_playing"]
    assert len([1 for name, _ in d.calls if name == "click"]) == 1


def test_clarification_is_available_without_actions_and_survives_in_history():
    d = FakeDesktop()
    brain = Brain(d, [])
    brain.client = FakeModel(finished("clarification", "The video tab or the YouTube homepage?"), finished("clarification", "Which window?"))
    first = ask(brain, "The existing YouTube tab")
    assert first.status == "needs_clarification" and first.should_speak and not d.ran
    ask(brain, "The video one")
    assert any("video tab or" in m.get("content", "") for m in brain.client.requests[1]["messages"])


def test_action_acknowledgments_are_silent_but_weather_answers_are_spoken():
    brain = Brain(FakeDesktop(), [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("open_app", '{"name":"Calendar"}')]), finished("action", "Calendar is open."))
    result = ask(brain, "Open Calendar")
    assert result.status == "completed" and not result.should_speak and result.answer == ""
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("find_elements", '{"query":"Cairo"}')]), finished("information", "It is 22 degrees in Cairo."))
    result = ask(brain, "How is the weather?")
    assert result.status == "answered" and result.should_speak


@pytest.mark.parametrize("result", [{"error": "Not found"}, {"refused": "Protected window"}, {"needs_clarification": "Which tab?"}])
def test_model_cannot_silence_a_failed_or_ambiguous_result(result):
    outcome = Outcome(steps=[Step("click_element", {}, result, False, 0, 0, 0)])
    outcome.finish("action", "Done")
    assert outcome.should_speak and outcome.status in {"failed", "needs_clarification"}


def test_accepted_click_is_not_counted_as_verified_completion():
    outcome = Outcome(steps=[Step("click_element", {}, {"accepted": True}, False, 0, 0, 0)])
    outcome.finish("action", "Done")
    assert outcome.status == "unverified" and outcome.verified_at is None


def test_missing_or_malformed_terminal_reply_cannot_claim_completion():
    outcome = Outcome()
    outcome.finish("action", "Done")
    assert outcome.status == "failed"
    outcome.finish("other", "Done")
    assert outcome.status == "failed" and outcome.should_speak


def test_tab_and_media_policy_preserves_explicit_new_tab_and_keyboard_commands():
    assert policy_error("YouTube tab", "open_app", {"url": "https://youtube.com"})
    assert policy_error("An already existing tab for YouTube", "hotkey", {"keys": ["cmd", "t"]})
    assert not policy_error("Open a new YouTube tab", "open_app", {"url": "https://youtube.com"})
    assert policy_error("Play the video", "press_key", {"key": "space"})
    assert not policy_error("Press Space to play the video", "press_key", {"key": "space"})


def test_bad_model_tab_navigation_is_blocked_before_driver_dispatch():
    d = FakeDesktop()
    brain = Brain(d, [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("open_app", '{"name":"Google Chrome","url":"https://youtube.com"}')]), finished("action"))
    result = ask(brain, "YouTube tab")
    assert not d.ran and result.status == "failed"


def test_last_tool_time_is_later_than_first_tool_and_clarification_has_no_completion():
    brain = Brain(FakeDesktop(), [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("select_tab", '{"query":"YouTube"}')]), finished("action"))
    result = ask(brain, "YouTube tab")
    assert result.first_tool_at <= result.last_tool_at == result.verified_at


def test_a_model_error_after_an_action_keeps_the_action_evidence():
    brain = Brain(FakeDesktop(), [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("open_app", '{"name":"Calendar"}')]))
    result = ask(brain, "Open Calendar")
    assert result.status == "failed" and len(result.steps) == 1 and result.should_speak


@pytest.mark.parametrize("kind", ["action", "information"])
def test_an_observation_cannot_hide_an_earlier_refusal(kind):
    outcome = Outcome(steps=[Step("click_element", {}, {"refused": "Protected control"}, False, 0, 0, 0),
                             Step("find_elements", {}, {"matches": []}, True, 0, 0, 0)])
    outcome.finish(kind, "Done")
    assert outcome.status == "failed" and outcome.should_speak


def test_a_mislabeled_action_acknowledgment_is_not_spoken():
    brain = Brain(FakeDesktop(), [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("open_app", '{"name":"Calendar"}')]),
                             finished("information", "Calendar is open."))
    outcome = ask(brain, "Open Calendar")
    assert outcome.status == "completed" and not outcome.should_speak


def test_a_lookup_does_not_turn_an_action_ack_into_an_informational_answer():
    brain = Brain(FakeDesktop(), [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("open_app", '{"name":"Calendar"}')]),
                             SimpleNamespace(content="", tool_calls=[call("get_desktop_context")]),
                             finished("information", "Calendar is open."))
    outcome = ask(brain, "Open Calendar")
    assert outcome.status == "completed" and not outcome.should_speak


def test_ambiguous_tool_result_stops_before_the_model_can_guess_a_candidate():
    class Ambiguous(FakeDesktop):
        async def dispatch(self, name, args):
            self.ran.append(name)
            return {"needs_clarification": "The video or the homepage?", "matches": [{"id": 1}, {"id": 2}]}, 0
    d = Ambiguous()
    brain = Brain(d, [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("select_tab", '{"query":"YouTube"}')]),
                             SimpleNamespace(content="", tool_calls=[call("click_element", '{"id":2}')]))
    outcome = ask(brain, "YouTube tab")
    assert outcome.status == "needs_clarification" and d.ran == ["select_tab"]
    assert len(brain.client.requests) == 1


def test_wait_after_partial_work_retains_evidence_for_the_next_turn():
    brain = Brain(FakeDesktop(), [])
    brain.client = FakeModel(SimpleNamespace(content="", tool_calls=[call("open_app", '{"name":"Calendar"}')]),
                             SimpleNamespace(content="", tool_calls=[call("wait")]))
    outcome = ask(brain, "Open Calendar")
    assert outcome.status == "needs_clarification" and len(outcome.steps) == 1
    assert len(brain.history) == 1 and "Calendar" in json.dumps(brain.history)


def test_tab_intent_guard_handles_aliases_and_explicit_navigation():
    assert policy_error("Existing YouTube tab", "hotkey", {"keys": ["command", "t"]})
    assert policy_error("Another existing YouTube tab", "open_app", {"url": "https://youtube.com"})
    assert not policy_error("Go to youtube.com in this tab", "open_app", {"url": "https://youtube.com"})


@pytest.mark.asyncio
async def test_external_navigation_invalidates_a_same_label_click_handle():
    d = Driver({1: [control(1, "Play")]})
    handle = (await d.find_elements("Play"))["matches"][0]["id"]
    d.windows[0]["title"] = "Another video"
    d.trees[1] = [control(2, "Play")]
    assert "error" in await d.click_element(handle)
    assert not any(name == "click" for name, _ in d.calls)


@pytest.mark.asyncio
async def test_same_title_but_changed_tree_cannot_redirect_old_handle():
    d = Driver({1: [control(1, "Play"), control(2, "Video A")]})
    handle = (await d.find_elements("Play"))["matches"][0]["id"]
    d.trees[1] = [control(3, "Play"), control(4, "Video B")]
    assert "error" in await d.click_element(handle)
    assert not any(name == "click" for name, _ in d.calls)

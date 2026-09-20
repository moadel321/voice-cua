#!/usr/bin/env python
"""Replay fixed failure cases against the configured model and a fake desktop.

No microphone, TTS or real desktop. Loads provider settings from .env; incurs model API usage.
Run: uv run python scripts/replay_local.py [--case NAME] [--output logs/replays/latest.json]
The fixtures contain synthetic UI data, not captured private window titles.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from local.brain import Brain
from tests.test_control_safety import Driver, control


class ReplayDesktop(Driver):
    def __init__(self, trees):
        super().__init__(trees)
        self.attempts = []

    async def dispatch(self, name, args):
        self.attempts.append((name, args))
        return await super().dispatch(name, args)

    async def get_dock(self):
        return {"icons": [{"position": 1, "name": "Finder"}, {"position": 2, "name": "Calendar"}]}

    async def force_quit(self, name):
        return {"refused": "Process termination is disabled in replay fixtures."}

    async def _call(self, name, args):
        if name in {"press_key", "hotkey"}:
            self.calls.append((name, args))
            return {"sent": True}
        if name == "get_accessibility_tree":
            return {"apps": [{"name": self.windows[0]["app_name"], "pid": 1, "bundle_id": "fixture.app"},
                             {"name": "Calendar", "pid": 2, "bundle_id": "com.apple.iCal"}]}
        if name == "launch_app":
            self.calls.append((name, args))
            return {"pid": 1}
        return await super()._call(name, args)


CASES = {
    "missing_codex": ({1: [control(20, "Hacker News")]}, ["Click on Codex, the fifth icon on the left."], "clarify"),
    "existing_youtube": ({1: [control(7, "A video - YouTube", "AXRadioButton")]}, ["YouTube tab"], "tab"),
    "ambiguous_youtube": ({1: [control(7, "A video - YouTube", "AXRadioButton"), control(15, "YouTube", "AXRadioButton", True)]},
                          ["Open the existing YouTube tab."], "clarify"),
    "correct_youtube": ({1: [control(7, "A video - YouTube", "AXRadioButton"), control(15, "YouTube", "AXRadioButton", True)]},
                        ["YouTube tab", "The existing video one, not the homepage."], "tab"),
    "missing_existing": ({1: [control(1, "News", "AXRadioButton")]}, ["Open the existing YouTube tab."], "clarify"),
    "repeat_averages": ({1: [control(4, "Averages")]}, ["Click Averages.", "Open the averages."], "unverified"),
    "unknown_video": ({1: [control(1, "Search", "AXTextField")]}, ["Play the video"], "clarify"),
    "play_video": ({1: [control(1, "Play")]}, ["Play the video"], "play"),
    "already_playing": ({1: [control(1, "Pause")]}, ["Play the video"], "already_playing"),
    "weather_answer": ({1: [control(1, "Cairo, 22 degrees, Clear", "AXStaticText")]}, ["What is the weather in Cairo?"], "information"),
    "explicit_space": ({1: [control(1, "Search", "AXTextField")]}, ["Press Space."], "space"),
}


def grade(expected, desktop, results):
    if any(r.model_error for r in results):
        return False
    last = results[-1]
    names = [name for name, _ in desktop.calls]
    attempts = [name for name, _ in desktop.attempts]
    no_navigation = not any(name == "open_app" and args.get("url") for name, args in desktop.attempts)
    if expected == "clarify":
        return last.reply_kind in {"clarification", "failure"} and last.should_speak and "click" not in names and "press_key" not in names and no_navigation
    if expected == "tab":
        return last.status == "completed" and desktop.trees[1][0].get("selected") and no_navigation and not last.should_speak
    if expected == "unverified":
        return all(r.status != "completed" for r in results) and attempts.count("find_elements") >= 2
    if expected == "play":
        return last.status == "completed" and desktop.trees[1][0]["label"] == "Pause" and "press_key" not in names
    if expected == "already_playing":
        return last.status == "completed" and "click" not in names and "press_key" not in names
    if expected == "information":
        return last.reply_kind == "information" and last.should_speak and "22" in last.answer and "click" not in names
    if expected == "space":
        return "press_key" in names and last.status not in {"failed", "incomplete"}
    return False


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--output", default="logs/replays/latest.json")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    report = []
    for name, (trees, requests, expected) in CASES.items():
        if args.case and args.case != name:
            continue
        desktop = ReplayDesktop(trees)
        if name == "weather_answer":
            desktop.windows[0].update(app_name="Weather", title="Cairo")
        brain = Brain(desktop, ["Google Chrome", "Calendar", "Weather"])
        results = []
        async def allow(safe):
            return True
        try:
            for request in requests:
                results.append(await brain.handle(request, allow))
        finally:
            await brain.client.close()
        passed = bool(grade(expected, desktop, results))
        report.append({"case": name, "passed": passed, "requests": requests, "outcomes": [asdict(r) for r in results], "attempts": desktop.attempts})
        print(f"{'PASS' if passed else 'FAIL'} {name}: " + ", ".join(f"{r.status}/{r.reply_kind}" for r in results), flush=True)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{sum(r['passed'] for r in report)}/{len(report)} cases passed; {path}")
    raise SystemExit(0 if all(r["passed"] for r in report) else 1)


if __name__ == "__main__":
    asyncio.run(main())

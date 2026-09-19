"""One markdown file per launch, in logs/runs/. Each thing that was heard gets one section:
what was heard, the timings, what the model thought, and the action it chose (or why there
was none). Every section is written to disk at once, so a crash or Ctrl+C loses nothing.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path


def ms(value) -> str:
    return "–" if value is None else f"{value} ms"


class RunLog:
    def __init__(self, folder: Path, settings: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.md"
        self.records: list[dict] = []
        lines = [f"# Voice run {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
        lines += [f"- {key}: {value}" for key, value in settings.items()]
        self._write("\n".join(lines) + "\n")

    def _write(self, text: str) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n")

    def add(self, record: dict) -> None:
        """record is the same dict that goes to local_events.jsonl."""
        self.records.append(record)
        lines = [f'## {len(self.records)} · {time.strftime("%H:%M:%S", time.localtime(record["ts"]))} · "{record["text"]}"', ""]
        if record.get("already_done"):
            lines += [f"Later part of a sentence. Already done: {'; '.join(record['already_done'])}", ""]
        lines += [
            "| transcribe | wait before work | model, first call | voice end to action |",
            "|---|---|---|---|",
            f"| {ms(record['stt_ms'])} | {ms(record['silence_before_work_ms'])} | {ms(record['llm_ms'])} | {ms(record['voice_end_to_action_ms'])} |",
            "",
        ]
        for number, thought in enumerate(record["reasoning"], 1):
            label = "Thinking" if len(record["reasoning"]) == 1 else f"Thinking, model call {number}"
            lines.append(f"**{label}:** {' '.join(thought.split()) or '(none)'}")
        for step in record["steps"]:
            lane = "safe, ran at once" if step["safe"] else f"risky, waited {step['wait_ms']} ms for silence"
            lines.append(f"**Action:** `{step['tool']} {json.dumps(step['args'])}` ({lane}, tool took {step['tool_ms']} ms) → `{json.dumps(step['result'])[:300]}`")
        if record.get("no_action"):
            lines.append(f"**{'Stopped' if record['steps'] else 'No action'}:** {record['no_action']}")
        if record["steps"] and record["answer"]:
            lines.append(f"**Answer:** {record['answer']}")
        self._write("\n".join(lines) + "\n")

    def note(self, line: str) -> None:
        """One more line under the section that was written last."""
        self._write(line + "\n")

    def close(self) -> None:
        acted = [r for r in self.records if r["steps"]]
        timed = [r["voice_end_to_action_ms"] for r in self.records if r["voice_end_to_action_ms"] is not None]
        model = [r["llm_ms"] for r in self.records if r["llm_ms"]]
        lines = ["## Summary", "", f"- heard: {len(self.records)}, acted on: {len(acted)}, no action: {len(self.records) - len(acted)}"]
        if timed:
            lines.append(f"- voice end to action: median {round(statistics.median(timed))} ms, fastest {min(timed)} ms, slowest {max(timed)} ms")
        if model:
            lines.append(f"- model, first call: median {round(statistics.median(model))} ms")
        self._write("\n".join(lines))

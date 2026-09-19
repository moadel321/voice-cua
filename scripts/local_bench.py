#!/usr/bin/env python
"""Speed of a local model (LM Studio) against gpt-5.6-luna, on this demo's real job.

Part A  raw speed of the local model: reading a fresh 2k-token prompt, reading it again
        (prompt cache), and writing tokens.
Part B  the real job: same instructions, same ten tools, one spoken request in, one tool
        call out. Time is from sending the request to the finished tool call, streamed,
        for the local model and for Luna from this same Mac. Nothing is executed.

Run: uv run python scripts/local_bench.py [--model qwen/qwen3.8-27b] [--runs 1]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from openai import OpenAI

from server import app as srv
from server.desktop import TOOLS
from server.prompts import backend_instructions

APPS = ["Calculator", "Cursor", "Finder", "Ghostty", "Google Chrome", "Safari", "Slack", "System Settings", "Visual Studio Code"]
SENTENCES = [
    "Open Google Chrome",
    "Close this window",
    "Open the third tab in Chrome",
    "Minimise Chrome",
    "Open youtube.com",
    "Scroll down",
    "Make this full screen",
    "Click the Send button in Slack",
    "Stop the video",
    "What tabs do I have open?",
]
CHAT_TOOLS = [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}} for t in TOOLS]


def power_state() -> str:
    out = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    mode = next((line.split()[-1] for line in out.splitlines() if " powermode" in line), "?")
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
    names = {"0": "Automatic", "1": "Low Power", "2": "High Power"}
    return f"{names.get(mode, mode)} mode, {'on battery' if 'Battery' in batt else 'plugged in'}"


def stream_chat(client: OpenAI, model: str, messages: list, extra: dict, tools: list | None, max_tokens: int) -> dict:
    started = time.perf_counter()
    first = last = None
    calls: dict[int, dict] = {}
    usage = None
    kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=0, max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True}, extra_body=extra, **kwargs,
    )
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue
        now = time.perf_counter()
        first = first or now
        last = now
        for call in chunk.choices[0].delta.tool_calls or []:
            entry = calls.setdefault(call.index, {"name": "", "args": ""})
            if call.function and call.function.name:
                entry["name"] = call.function.name
            if call.function and call.function.arguments:
                entry["args"] += call.function.arguments
    done = time.perf_counter()
    return {
        "first_s": (first or done) - started,
        "gen_window_s": (last - first) if first and last else 0.0,
        "total_s": done - started,
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
        "calls": [f"{c['name']} {c['args']}" for c in calls.values()],
    }


def luna_call(client: OpenAI, text: str) -> dict:
    started = time.perf_counter()
    call_done = None
    calls = []
    tokens = 0
    with client.responses.stream(
        model=srv.BACKEND_MODEL, instructions=backend_instructions(APPS), input=text, tools=TOOLS,
        tool_choice="auto", parallel_tool_calls=False, reasoning={"effort": srv.BACKEND_EFFORT}, max_output_tokens=400,
    ) as stream:
        for event in stream:
            if event.type == "response.output_item.done" and event.item.type == "function_call":
                call_done = call_done or time.perf_counter()
                calls.append(f"{event.item.name} {event.item.arguments}")
            elif event.type == "response.completed":
                tokens = event.response.usage.output_tokens
    done = time.perf_counter()
    return {"total_s": (call_done or done) - started, "output_tokens": tokens, "calls": calls}


def same_call(a: list[str], b: list[str]) -> bool:
    def norm(call: str) -> tuple:
        name, _, args = call.partition(" ")
        data = json.loads(args or "{}")
        return name, json.dumps({k: v for k, v in data.items() if v not in (None, "null", "")}, sort_keys=True)
    return bool(a) and bool(b) and norm(a[0]) == norm(b[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen/qwen3.8-27b")
    parser.add_argument("--base-url", default="http://localhost:1234/v1")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--skip-luna", action="store_true")
    args = parser.parse_args()

    load_dotenv(srv.ROOT / ".env", override=True)
    local = OpenAI(base_url=args.base_url, api_key="lm-studio", timeout=300)
    system = backend_instructions(APPS)
    off = {"reasoning_effort": "none"}
    print(f"Mac power state: {power_state()}\nLocal model: {args.model}\n")

    print("PART A  raw speed of the local model")
    cold = []
    for _ in range(2):
        fresh = [{"role": "system", "content": f"Session {uuid.uuid4().hex}.\n{system}"}, {"role": "user", "content": "Close this window"}]
        r = stream_chat(local, args.model, fresh, off, CHAT_TOOLS, 1)
        cold.append(r["prompt_tokens"] / r["total_s"])
        print(f"  read a fresh prompt: {r['prompt_tokens']} tokens in {r['total_s']:.2f} s = {cold[-1]:.0f} tokens/s")
    same = [{"role": "system", "content": system}, {"role": "user", "content": "Close this window"}]
    stream_chat(local, args.model, same, off, CHAT_TOOLS, 1)
    r = stream_chat(local, args.model, same, off, CHAT_TOOLS, 1)
    print(f"  read the same prompt again (cache): {r['total_s']:.2f} s")
    r = stream_chat(local, args.model, [{"role": "user", "content": "Write 200 words about the ocean."}], off, None, 220)
    speed = (r["output_tokens"] - 1) / r["gen_window_s"] if r["gen_window_s"] else 0
    print(f"  write: {r['output_tokens']} tokens in {r['gen_window_s']:.1f} s = {speed:.1f} tokens/s\n")

    print("PART B  the demo's real job, request in to finished tool call out")
    rows = []
    for label, extra in (("thinking off", off), ("thinking on (default)", {})):
        stream_chat(local, args.model, [{"role": "system", "content": system}, {"role": "user", "content": "Open Finder"}], extra, CHAT_TOOLS, 400)  # warm this template
        for sentence in SENTENCES:
            for _ in range(args.runs):
                r = stream_chat(local, args.model, [{"role": "system", "content": system}, {"role": "user", "content": sentence}], extra, CHAT_TOOLS, 400)
                rows.append((label, sentence, r))
    luna = {}
    if not args.skip_luna:
        cloud = OpenAI()
        luna_call(cloud, "Open Finder")
        for sentence in SENTENCES:
            luna[sentence] = [luna_call(cloud, sentence) for _ in range(args.runs)]

    for label in ("thinking off", "thinking on (default)"):
        mine = [(s, r) for l, s, r in rows if l == label]
        times = [r["total_s"] for _, r in mine]
        agree = sum(same_call(r["calls"], luna[s][0]["calls"]) for s, r in mine if s in luna)
        print(f"\n  LOCAL, {label}: median {statistics.median(times):.2f} s, fastest {min(times):.2f} s, slowest {max(times):.2f} s"
              + (f", same tool call as Luna on {agree} of {len(mine)}" if luna else ""))
        for s, r in mine:
            print(f"    {r['total_s']:6.2f} s  {r['output_tokens']:3d} tok  {s!r} -> {'; '.join(r['calls'])[:95] or 'NO TOOL CALL'}")
    if luna:
        times = [r["total_s"] for runs in luna.values() for r in runs]
        print(f"\n  LUNA from this Mac (public API, streamed): median {statistics.median(times):.2f} s, fastest {min(times):.2f} s, slowest {max(times):.2f} s")
        for s, runs in luna.items():
            r = runs[0]
            print(f"    {r['total_s']:6.2f} s  {r['output_tokens']:3d} tok  {s!r} -> {'; '.join(r['calls'])[:95] or 'NO TOOL CALL'}")


if __name__ == "__main__":
    main()

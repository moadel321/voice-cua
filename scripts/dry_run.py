#!/usr/bin/env python
"""What would the backend do? Asks the backend model for its first tool call and runs nothing.

Same model, instructions and tools as the live app, so this is the quick way to
check a prompt change without touching the desktop.

Run: uv run python scripts/dry_run.py "open the third tab in Chrome" "close this window"
     uv run python scripts/dry_run.py            (runs the built-in list)
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from openai import AsyncOpenAI

from server import app as srv
from server.desktop import TOOLS
from server.prompts import backend_instructions

DEFAULT = [
    "Open the third tab that I have in Chrome",
    "Go to the last tab",
    "Switch to the tab with YouTube",
    "Close this window",
    "Open Google Chrome",
    "Open youtube.com",
    "Make this full screen",
    "Scroll down",
    "Click the Sign in button",
    "What tabs do I have open?",
]
APPS = ["Calculator", "Finder", "Google Chrome", "Safari", "Slack", "System Settings", "Visual Studio Code"]


async def main() -> None:
    load_dotenv(srv.ROOT / ".env", override=True)
    sentences = sys.argv[1:] or DEFAULT
    async with AsyncOpenAI() as client:
        for sentence in sentences:
            started = time.perf_counter()
            response = await client.responses.create(
                model=srv.BACKEND_MODEL,
                instructions=backend_instructions(APPS),
                input=sentence,
                tools=TOOLS,
                tool_choice="auto",
                parallel_tool_calls=False,
                reasoning={"effort": srv.BACKEND_EFFORT},
                max_output_tokens=400,
            )
            ms = (time.perf_counter() - started) * 1000
            calls = [f"{o.name} {json.dumps(json.loads(o.arguments))}" for o in response.output if o.type == "function_call"]
            print(f"{ms:5.0f} ms  {sentence!r}\n          -> {'; '.join(calls) or 'no tool: ' + (response.output_text or '')[:120]}")


if __name__ == "__main__":
    asyncio.run(main())

"""cua-driver wrappers. Every driver argument in this project lives in this file.

The backend model sees ten small tools. Code resolves pids, window ids and
coordinates, so the model never handles them.

Measured on this Mac (cua-driver 0.28.2, macOS 27), which shaped the choices below:
- `list_apps` takes about 1 s, so it is cached and never on the hot path.
- `list_windows` takes about 4 ms and `get_accessibility_tree` about 20 ms.
- `bring_to_front` only activates the app when it gets the real window id.
  Apps also own untitled 28 px ghost windows, and those make it report "partial".
- `hotkey` with scope "desktop" takes about 50 ms.
- A click by element token returns after about 2.5 s. A click by pixel returns
  in about 100 ms, so `click_element` clicks the center of the element frame.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import re
import shutil
import time
import unicodedata
from typing import Any

from mcp import Client, StdioServerParameters

PAGE_TITLE = "Voice CUA"
DRIVER_APP = "Cua Driver"
MENU_ROLES = {"AXMenuBar", "AXMenuBarItem", "AXMenu", "AXMenuItem", "AXWindow", "AXApplication"}
MAX_MATCHES = 40


class DriverError(Exception):
    """The driver refused or failed a call. The text is safe to show the model."""


# ---------------------------------------------------------------- pure helpers


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text)).strip()


def real_windows(windows: list[dict]) -> list[dict]:
    """Drop the driver's own overlay and the 28 px ghost windows apps own."""
    return [
        w
        for w in windows
        if w.get("app_name") != DRIVER_APP and (w.get("bounds") or {}).get("height", 0) > 60
    ]


def frontmost_window(windows: list[dict]) -> dict | None:
    """The on-screen window closest to the front. Higher z_index is closer."""
    candidates = [w for w in real_windows(windows) if w.get("is_on_screen") and w.get("z_index") is not None]
    return max(candidates, key=lambda w: w["z_index"]) if candidates else None


def best_window(windows: list[dict]) -> dict | None:
    """The window to raise for an app: titled and on screen first."""
    wins = real_windows(windows)
    if not wins:
        return None
    return max(wins, key=lambda w: (bool(w.get("title")), bool(w.get("is_on_screen")), w.get("z_index") or 0))


def resolve_app(name: str, apps: list[dict]) -> dict | None:
    """Match a spoken app name to an installed or running app.

    Exact name wins, then a whole-word match ("code" gives Visual Studio Code,
    not Xcode), then prefix, then substring, then a close spelling. Running
    apps win ties, then shorter names.
    """
    want = _norm(name)
    if not want:
        return None
    scored: list[tuple[int, int, int, dict]] = []
    for app in apps:
        have = _norm(app.get("name", ""))
        if not have:
            continue
        if have == want:
            rank = 0
        elif want in have.split() or all(word in have.split() for word in want.split()):
            rank = 1
        elif have.startswith(want):
            rank = 2
        elif want in have:
            rank = 3
        elif difflib.SequenceMatcher(None, want, have).ratio() >= 0.8:
            rank = 4
        else:
            continue
        running = 0 if app.get("running") or app.get("pid") else 1
        scored.append((rank, running, len(have), app))
    if not scored:
        return None
    return min(scored, key=lambda row: row[:3])[3]


def guard_hotkey(keys: list[str], front: dict | None, windows: list[dict]) -> str | None:
    """Refuse the two shortcuts that would kill the demo page itself."""
    pressed = {k.lower() for k in keys}
    if not front or not pressed & {"cmd", "command"}:
        return None
    if "w" in pressed and PAGE_TITLE in (front.get("title") or ""):
        return "That is my own control page, so I left it open."
    if "q" in pressed and any(
        w.get("pid") == front.get("pid") and PAGE_TITLE in (w.get("title") or "") for w in windows
    ):
        return f"My control page runs inside {front.get('app_name')}, so I did not quit it."
    return None


def element_center_px(frame: dict, window_bounds: dict, scale: float) -> tuple[float, float]:
    """Element frames are global screen points. Pixel clicks want window-local pixels."""
    x = (frame["x"] + frame["w"] / 2 - window_bounds["x"]) * scale
    y = (frame["y"] + frame["h"] / 2 - window_bounds["y"]) * scale
    return x, y


def compact_elements(elements: list[dict], query: str) -> list[dict]:
    """Keep the rows that match the query themselves, without menus and ancestors."""
    want = _norm(query)
    rows = [e for e in elements if e.get("role") not in MENU_ROLES]
    hits = [e for e in rows if want and want in _norm(f"{e.get('label') or ''} {e.get('value') or ''}")]
    out = []
    for e in (hits or rows)[:MAX_MATCHES]:
        row = {"id": e["element_index"], "role": (e.get("role") or "").removeprefix("AX").lower()}
        if e.get("label"):
            row["label"] = e["label"]
        if e.get("value"):
            row["value"] = str(e["value"])[:80]
        out.append(row)
    return out


def normalize_url(url: str) -> str:
    url = url.strip()
    return url if re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I) else f"https://{url}"


# ---------------------------------------------------------------- tool schemas


def _tool(name: str, description: str, properties: dict[str, dict]) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


_STR = {"type": "string"}
_OPT_STR = {"type": ["string", "null"]}

TOOLS: list[dict] = [
    _tool(
        "open_app",
        "Open an app and bring it to the front. Pass url to open a page or file in it.",
        {"name": {**_STR, "description": "App name, e.g. Google Chrome"}, "url": _OPT_STR},
    ),
    _tool("switch_to_app", "Bring an app that is already running to the front.", {"name": _STR}),
    _tool(
        "hotkey",
        "Press a keyboard shortcut in the frontmost app. Modifiers first, one key last. "
        "Examples: close window [cmd,w], quit [cmd,q], new tab [cmd,t], minimize [cmd,m], "
        "full screen [ctrl,cmd,f], undo [cmd,z], address bar [cmd,l].",
        {"keys": {"type": "array", "items": _STR}},
    ),
    _tool(
        "press_key",
        "Press one key in the frontmost app: return, tab, escape, space, delete, up, down, left, right, "
        "pageup, pagedown, home, end, or a letter or digit.",
        {"key": _STR},
    ),
    _tool("type_text", "Type text into the focused field of the frontmost app.", {"text": _STR}),
    _tool(
        "scroll",
        "Scroll the frontmost window.",
        {
            "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            "pages": {"type": ["integer", "null"], "description": "How many pages. Default 1."},
        },
    ),
    _tool(
        "menu",
        "Choose an item from the frontmost app's menu bar, e.g. [File, New Window].",
        {"path": {"type": "array", "items": _STR}},
    ),
    _tool(
        "find_elements",
        "Find buttons, links, fields and other controls in the frontmost window whose label contains "
        "the query. Returns ids for click_element.",
        {"query": _STR},
    ),
    _tool(
        "click_element",
        "Click a control by the id returned from the latest find_elements call.",
        {"id": {"type": "integer"}, "double": {"type": ["boolean", "null"]}},
    ),
    _tool("get_desktop_context", "The frontmost app and window title, and the running apps.", {}),
]


# ---------------------------------------------------------------- the driver


class Desktop:
    def __init__(self) -> None:
        binary = shutil.which("cua-driver")
        if not binary:
            raise RuntimeError("cua-driver is not on PATH")
        self._params = StdioServerParameters(command=binary, args=["mcp"])
        self._client: Client | None = None
        self._lock = asyncio.Lock()
        self._scale = 2.0
        self._installed: list[dict] = []
        self._found: dict[int, dict] = {}
        self._found_window: dict | None = None

    async def __aenter__(self) -> "Desktop":
        self._client = await Client(self._params).__aenter__()
        size = await self._call("get_screen_size", {})
        self._scale = float(size.get("scale_factor") or 2.0)
        # About 1 s, and the daemon answers calls one at a time, so pay it here, not during a command.
        await self.refresh_installed()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client:
            await self._client.__aexit__(*exc)

    async def _call(self, tool: str, args: dict) -> dict:
        assert self._client, "Desktop is not started"
        result = await self._client.call_tool(tool, args)
        text = " ".join(getattr(block, "text", "") for block in result.content).strip()
        if result.is_error:
            raise DriverError(text or f"{tool} failed")
        data = result.structured_content
        return data if isinstance(data, dict) else {"text": text}

    async def refresh_installed(self) -> None:
        self._installed = (await self._call("list_apps", {})).get("apps", [])

    def installed_names(self) -> list[str]:
        return sorted({a["name"].strip("‎ ") for a in self._installed if a.get("name")})

    async def _windows(self, **args: Any) -> list[dict]:
        return (await self._call("list_windows", args)).get("windows", [])

    async def _front(self) -> dict:
        front = frontmost_window(await self._windows(on_screen_only=True))
        if not front:
            raise DriverError("No window is in front right now.")
        return front

    # ------------------------------------------------------------ the tools

    async def open_app(self, name: str, url: str | None = None) -> dict:
        tree = await self._call("get_accessibility_tree", {})
        running = [{**a, "running": True} for a in tree.get("apps", [])]
        app = resolve_app(name, running)
        if not app and not self._installed:
            await self.refresh_installed()
        app = app or resolve_app(name, self._installed)
        if not app:
            return {"error": f"No app named {name!r} is installed."}

        pid = app.get("pid") or 0
        window = best_window(await self._windows(pid=pid)) if pid else None
        if url or not window:
            args: dict[str, Any] = {"bundle_id": app["bundle_id"]}
            if url:
                args["urls"] = [normalize_url(url)]
            pid = (await self._call("launch_app", args)).get("pid") or pid
            for _ in range(30):
                window = best_window(await self._windows(pid=pid))
                if window:
                    break
                await asyncio.sleep(0.1)
        front_args = {"pid": pid, "window_id": window["window_id"]} if window else {"pid": pid}
        status = (await self._call("bring_to_front", front_args)).get("status")
        return {"ok": True, "app": app["name"].strip("‎ "), "in_front": status == "activated"}

    async def switch_to_app(self, name: str) -> dict:
        return await self.open_app(name)

    async def hotkey(self, keys: list[str]) -> dict:
        windows = await self._windows(on_screen_only=True)
        refusal = guard_hotkey(keys, frontmost_window(windows), windows)
        if refusal:
            return {"refused": refusal}
        await self._call("hotkey", {"keys": keys, "scope": "desktop"})
        return {"ok": True}

    async def press_key(self, key: str) -> dict:
        await self._call("press_key", {"key": key, "scope": "desktop"})
        return {"ok": True}

    async def type_text(self, text: str) -> dict:
        await self._call("type_text", {"text": text, "scope": "desktop"})
        return {"ok": True}

    async def scroll(self, direction: str, pages: int | None = None) -> dict:
        front = await self._front()
        await self._call(
            "scroll",
            {
                "pid": front["pid"],
                "window_id": front["window_id"],
                "direction": direction,
                "by": "page",
                "amount": max(1, pages or 1),
            },
        )
        return {"ok": True}

    async def menu(self, path: list[str]) -> dict:
        front = await self._front()
        await self._call("invoke_menu", {"pid": front["pid"], "window_id": front["window_id"], "path": path})
        return {"ok": True}

    async def find_elements(self, query: str) -> dict:
        front = await self._front()
        state = await self._call(
            "get_window_state",
            {"pid": front["pid"], "window_id": front["window_id"], "include_screenshot": False, "query": query},
        )
        elements = state.get("elements") or []
        self._found = {e["element_index"]: e for e in elements}
        self._found_window = front
        return {"window": front.get("title") or front.get("app_name"), "matches": compact_elements(elements, query)}

    async def click_element(self, id: int, double: bool | None = None) -> dict:
        element, window = self._found.get(id), self._found_window
        if not element or not window:
            return {"error": "Unknown id. Call find_elements first."}
        target = {"pid": window["pid"], "window_id": window["window_id"]}
        frame = element.get("frame") or {}
        if frame.get("w", 0) < 3 or frame.get("h", 0) < 3:
            await self._call("click", {**target, "element_token": element["element_token"]})
            return {"ok": True}
        current = next((w for w in await self._windows(pid=window["pid"]) if w["window_id"] == window["window_id"]), None)
        if not current:
            return {"error": "That window is gone. Call find_elements again."}
        x, y = element_center_px(frame, current["bounds"], self._scale)
        await self._call("click", {**target, "x": x, "y": y, "count": 2 if double else 1})
        return {"ok": True}

    async def get_desktop_context(self) -> dict:
        tree = await self._call("get_accessibility_tree", {})
        front = frontmost_window(await self._windows(on_screen_only=True))
        return {
            "frontmost_app": front.get("app_name") if front else None,
            "frontmost_window": front.get("title") if front else None,
            "running_apps": [a["name"].strip("‎ ") for a in tree.get("apps", [])],
        }

    # ------------------------------------------------------------ dispatch

    async def dispatch(self, name: str, arguments: str | dict) -> tuple[dict, float]:
        """Run one tool call from the model. Returns the result and the milliseconds it took."""
        started = time.perf_counter()
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
            if name not in {t["name"] for t in TOOLS}:
                result: dict = {"error": f"Unknown tool {name}"}
            else:
                async with self._lock:
                    result = await getattr(self, name)(**args)
        except DriverError as err:
            result = {"error": str(err)}
        except (TypeError, ValueError) as err:
            result = {"error": f"Bad arguments: {err}"}
        except Exception as err:  # never leave the backend waiting for a result
            result = {"error": f"Internal error: {err!r}"}
        return result, (time.perf_counter() - started) * 1000

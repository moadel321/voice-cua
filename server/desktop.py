"""cua-driver wrappers. Every driver argument in this project lives in this file.

The backend model sees ten small tools. Code resolves pids, window ids and
coordinates, so the model never handles them.

Measured on this Mac (cua-driver 0.28.2, macOS 27), which shaped the choices below:
- `list_apps` takes about 1 s, so it is cached and never on the hot path.
- `list_windows` takes about 4 ms and `get_accessibility_tree` about 20 ms.
- `bring_to_front` only activates the app when it gets the real window id.
  Apps also own untitled 28 px ghost windows, and those make it report "partial".
- `hotkey` with scope "desktop" takes about 50 ms and lands at once, so shortcuts are
  the fast path and the prompt prefers them.
- Clicks are slow inside the driver (cua issue #3928). Measured on a Chrome tab:
    accessibility press by token: lands after about 1.5 s, returns after about 2.5 s, always worked
    pixel click, foreground:      lands after about 1.6 s, returns after about 2.6 s, worked
    pixel click, background:      returns in 0.1 s but Chrome's tab strip ignored it (fine on Calculator)
  `click_element` uses the accessibility press, and the foreground pixel click for the rest.
- Chrome lists its tabs as radio buttons under the window row. Pages have radio buttons too,
  see `tab_strip`.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import plistlib
import re
import shutil
import signal
import subprocess
import time
import unicodedata
from typing import Any

from mcp import Client, StdioServerParameters

PAGE_TITLE = "Voice CUA"
DRIVER_APP = "Cua Driver"
MENU_ROLES = {"AXMenuBar", "AXMenuBarItem", "AXMenu", "AXMenuItem", "AXWindow", "AXApplication"}
MAX_MATCHES = 40
# What the model may ask for, and the accessibility roles behind it. Chrome, Safari and
# Finder all expose their tabs as radio buttons, in left-to-right order.
ROLES = {
    "tab": {"AXRadioButton", "AXTab"},
    "button": {"AXButton", "AXPopUpButton", "AXMenuButton"},
    "link": {"AXLink"},
    "text field": {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"},
    "checkbox": {"AXCheckBox", "AXSwitch"},
}


class DriverError(Exception):
    """The driver refused or failed a call. The text is safe to show the model."""


# ---------------------------------------------------------------- pure helpers


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "").casefold()
    # Strip combining marks, not non-Latin letters (Arabic labels are common).
    text = "".join(c if c.isalnum() else " " for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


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


def tab_strip(rows: list[dict]) -> list[dict]:
    """Keep the app's own tab strip and drop tab-like rows inside the page.

    Seen live: a YouTube page has its own radio buttons ("All", "Podcasts", ...), which came
    back as tabs 1 to 8 ahead of the real Chrome tabs. Rows of one strip share a parent, and
    the app's strip is the group closest to the top of the window.
    """
    groups: dict[Any, list[dict]] = {}
    for row in rows:
        groups.setdefault(row.get("parent_index"), []).append(row)
    if len(groups) < 2:
        return rows
    top = lambda group: min((r.get("frame") or {}).get("y", float("inf")) for r in group)  # noqa: E731
    return min(groups.values(), key=top)


def compact_elements(elements: list[dict], query: str, role: str | None = None) -> list[dict]:
    """Keep the rows that match the query themselves, without menus and ancestors.

    With a role, rows keep their on-screen order and get a 1-based position, so
    "the third tab" is row 3 and not a guess.
    """
    want = _norm(query)
    rows = [e for e in elements if e.get("role") not in MENU_ROLES]
    if role:
        rows = [e for e in rows if e.get("role") in ROLES.get(role, set())]
    if role == "tab":
        rows = tab_strip(rows)
    hits = [e for e in rows if want and want in _norm(f"{e.get('label') or ''} {e.get('value') or ''}")]
    # Only an explicitly empty query enumerates. A miss (even punctuation-only) stays a miss.
    keep = {id(e) for e in (rows if not query.strip() else hits)}
    out = []
    for position, e in enumerate(rows, start=1):
        if id(e) not in keep:
            continue
        if len(out) >= MAX_MATCHES:
            break
        row = {"id": e["element_index"], "role": (e.get("role") or "").removeprefix("AX").lower()}
        if role:
            row["position"] = position
        if e.get("label"):
            row["label"] = re.sub(r" - Memory usage - [\d.]+ [KMG]B$", "", e["label"])  # Chrome hover text
        if e.get("value") and not role:
            row["value"] = str(e["value"])[:80]
        if e.get("selected"):
            row["selected"] = True
        out.append(row)
    return out


def dock_icons(prefs: dict) -> list[dict]:
    """Finder is always first and is not in the list. Apps that are running but not kept in the Dock are not here."""
    label = lambda item: (item.get("tile-data") or {}).get("file-label")  # noqa: E731
    names = ["Finder", *filter(None, map(label, prefs.get("persistent-apps") or []))]
    return [{"position": n, "name": name} for n, name in enumerate(names, start=1)]


def own_processes() -> set[int]:
    """This process and everything above it: the terminal that runs the app must not be killed."""
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        pid = int(out) if out.isdigit() else 0
    return pids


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
# One call instead of two: a backend round trip costs about 0.8 s, so "new tab in Chrome"
# must not be switch_to_app followed by hotkey.
_APP = {
    "type": ["string", "null"],
    "description": "App to bring to the front first, when the user named one. null means the app already in front.",
}

TOOLS: list[dict] = [
    _tool(
        "open_app",
        "Open an app and bring it to the front. Pass url to open a page or file in it.",
        {"name": {**_STR, "description": "App name, e.g. Google Chrome"}, "url": _OPT_STR},
    ),
    _tool("switch_to_app", "Bring an app that is already running to the front.", {"name": _STR}),
    _tool(
        "hotkey",
        "Press a macOS keyboard shortcut in the frontmost app. Modifiers first, one key last. "
        "Examples: close window [cmd,w], quit [cmd,q], new tab [cmd,t], tab number 3 [cmd,3], minimize [cmd,m], "
        "full screen [ctrl,cmd,f], undo [cmd,z], address bar [cmd,l]. "
        "The result says the keys were sent and gives the front window title before and after, "
        "which is how you check that a tab or window really changed.",
        {"keys": {"type": "array", "items": _STR}, "app": _APP},
    ),
    _tool(
        "press_key",
        "Press one key in the frontmost app: return, tab, escape, space, delete, up, down, left, right, "
        "pageup, pagedown, home, end, or a letter or digit.",
        {"key": _STR, "app": _APP},
    ),
    _tool("type_text", "Type text into the focused field of the frontmost app.", {"text": _STR, "app": _APP}),
    _tool(
        "scroll",
        "Scroll the frontmost window.",
        {
            "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            "pages": {"type": ["integer", "null"], "description": "How many pages. Default 1."},
            "app": _APP,
        },
    ),
    _tool(
        "menu",
        "Choose an item from the frontmost app's menu bar, e.g. [File, New Window].",
        {"path": {"type": "array", "items": _STR}, "app": _APP},
    ),
    _tool(
        "find_elements",
        "List controls in the frontmost window. query keeps rows whose label contains it, empty string keeps all. "
        "role keeps one kind and numbers the rows left to right with position, so use role tab to list browser "
        "tabs in order. Returns ids for click_element.",
        {"query": _STR, "role": {"type": ["string", "null"], "enum": [*ROLES, None]}, "app": _APP},
    ),
    _tool(
        "click_element",
        "Click a control by its current lookup id. IDs expire after an action or a new request. "
        "accepted means the click was sent, not that the requested view opened. Inspect the result.",
        {"id": {"type": "integer"}, "double": {"type": ["boolean", "null"]}},
    ),
    _tool(
        "select_tab",
        "Select an EXISTING browser tab by title across the app's windows. Never opens a URL. "
        "One match is selected and checked; multiple matches need clarification. "
        "Use find_elements with role tab after clarification to select a specific candidate.",
        {"query": _STR, "app": _APP},
    ),
    _tool(
        "play_media",
        "Find an explicit Play control in the current window and check for its Pause state. "
        "Does not send Space or guess a video from a page title. Ambiguous/missing controls need clarification.",
        {"app": _APP},
    ),
    _tool(
        "get_dock",
        "The icons in the Dock, left to right, with their position. Use it when the user points at the Dock by "
        "position (\"the fifth icon in the dock\"), then call open_app with that name.",
        {},
    ),
    _tool(
        "force_quit",
        "Force quit a running app. Unsaved work in it is lost. Only when the user says force quit or force close, "
        "or when a normal quit with cmd+q was tried and the app is still there.",
        {"name": {**_STR, "description": "App name, e.g. OpenCode"}},
    ),
    _tool(
        "get_desktop_context",
        "The frontmost app and window title, and running apps. Use for questions or resolving uncertain context. "
        "A title alone does not prove media playback or that a particular control changed.",
        {},
    ),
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
        self._next_id = 1

    def begin_request(self) -> None:
        """Keep history as context, never as permission to reuse an old click handle."""
        self._found.clear()
        self._found_window = None

    def _remember(self, matches: list[dict], elements: list[dict], window: dict, role: str | None) -> list[dict]:
        source = {e["element_index"]: e for e in elements}
        out = []
        for match in matches:
            handle = self._next_id
            self._next_id += 1
            self._found[handle] = {"element": source[match["id"]], "window": window, "role": role,
                                   "created": time.monotonic(), "before": elements}
            out.append({**match, "id": handle, "window": window.get("title") or "", "window_id": window["window_id"]})
        return out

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
        if status != "activated":
            return {"error": "The app did not come to the front.", "app": app["name"].strip("‎ "), "in_front": False}
        return {"ok": True, "app": app["name"].strip("‎ "), "in_front": True,
                "verified": not bool(url), "verification": "app_activated" if not url else "navigation_unverified"}

    async def switch_to_app(self, name: str) -> dict:
        return await self.open_app(name)

    async def _focus(self, app: str | None) -> dict | None:
        """Bring the named app forward before acting. Returns an error result, or None when ready."""
        if not app:
            return None
        front = frontmost_window(await self._windows(on_screen_only=True))
        if front and _norm(app) in _norm(front.get("app_name", "")):
            return None
        result = await self.open_app(app)
        return result if "error" in result else None

    async def _sent(self, before: dict | None) -> dict:
        """The driver can only say the keys went out. The window title shows what they did."""
        title = lambda w: f"{w.get('app_name')}: {w.get('title')}" if w else None  # noqa: E731
        # A minimize showed the old title at 150 ms and the new one at 300 ms, so look until it
        # changes. The keys have landed already: only a shortcut that changes nothing waits it out.
        for _ in range(7):
            await asyncio.sleep(0.1)
            after = frontmost_window(await self._windows(on_screen_only=True))
            if title(after) != title(before):
                break
        return {"sent": True, "window_before": title(before), "window_after": title(after)}

    async def hotkey(self, keys: list[str], app: str | None = None) -> dict:
        if len(keys) == 1:  # the driver wants at least one modifier here, and models do send ["space"]
            return await self.press_key(keys[0], app)
        if failed := await self._focus(app):
            return failed
        windows = await self._windows(on_screen_only=True)
        before = frontmost_window(windows)
        refusal = guard_hotkey(keys, before, windows)
        if refusal:
            return {"refused": refusal}
        await self._call("hotkey", {"keys": keys, "scope": "desktop"})
        return await self._sent(before)

    async def press_key(self, key: str, app: str | None = None) -> dict:
        if failed := await self._focus(app):
            return failed
        before = frontmost_window(await self._windows(on_screen_only=True))
        await self._call("press_key", {"key": key, "scope": "desktop"})
        return await self._sent(before)

    async def type_text(self, text: str, app: str | None = None) -> dict:
        if failed := await self._focus(app):
            return failed
        await self._call("type_text", {"text": text, "scope": "desktop"})
        return {"ok": True}

    async def scroll(self, direction: str, pages: int | None = None, app: str | None = None) -> dict:
        if failed := await self._focus(app):
            return failed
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

    async def menu(self, path: list[str], app: str | None = None) -> dict:
        if failed := await self._focus(app):
            return failed
        front = await self._front()
        await self._call("invoke_menu", {"pid": front["pid"], "window_id": front["window_id"], "path": path})
        return {"ok": True}

    async def _elements(self, window: dict) -> list[dict]:
        state = await self._call("get_window_state", {"pid": window["pid"], "window_id": window["window_id"], "include_screenshot": False})
        return state.get("elements") or []

    async def find_elements(self, query: str | None, role: str | None = None, app: str | None = None) -> dict:
        self.begin_request()
        if failed := await self._focus(app):
            return failed
        query = query or ""
        windows = await self._windows()
        front = frontmost_window(windows)
        if not front:
            raise DriverError("No window is in front right now.")
        others = [w for w in real_windows(windows) if w.get("pid") == front["pid"] and w["window_id"] != front["window_id"]
                  and (role == "tab" or w.get("is_on_screen"))]
        matches = []
        for window in [front, *others]:
            elements = await self._elements(window)
            rows = compact_elements(elements, query, role)
            matches.extend(self._remember(rows, elements, window, role))
            # Search dialogs on a miss, but enumerate tabs across ALL app windows.
            if rows and role != "tab":
                break
        return {"window": front.get("title") or front.get("app_name"), "matches": matches,
                "query": query, "status": "matched" if matches else "not_found"}

    @staticmethod
    def _same_control(element: dict, elements: list[dict]) -> dict | None:
        """Use a fresh token/frame. Never reinterpret an old numeric tree index."""
        candidates = [e for e in elements if e.get("role") == element.get("role")
                      and e.get("label", "") == element.get("label", "")]
        token = element.get("element_token")
        exact = [e for e in candidates if token and e.get("element_token") == token]
        if len(exact) == 1:
            return exact[0]
        # Tokens may change on a tree refresh. A unique named control in the same window is resolvable.
        return candidates[0] if element.get("label") and len(candidates) == 1 else None

    async def click_element(self, id: int, double: bool | None = None) -> dict:
        entry = self._found.get(id)
        self.begin_request()  # handles are one-use, including failed attempts
        if not entry or time.monotonic() - entry["created"] > 30:
            return {"error": "Expired or unknown id. Call find_elements again."}
        element, window = entry["element"], entry["window"]
        current = next((w for w in await self._windows(pid=window["pid"]) if w["window_id"] == window["window_id"]), None)
        if not current:
            return {"error": "That window is gone. Call find_elements again."}
        if current.get("title") != window.get("title"):
            return {"error": "The window's document changed. Find the control again before clicking."}
        fresh = await self._elements(current)
        # A new token is usable only when the observed control tree is otherwise unchanged.
        # A same-label button on a different page is not the previously found target.
        if element.get("element_token") not in {e.get("element_token") for e in fresh}:
            signature = lambda rows: [(e.get("role"), e.get("label"), e.get("parent_index"), e.get("selected"), e.get("value")) for e in rows]
            if signature(fresh) != signature(entry["before"]):
                return {"error": "The controls changed since the lookup. Find the target again."}
        element = self._same_control(element, fresh)
        if not element:
            return {"error": "That control changed or is ambiguous. Find it again before clicking."}
        target = {"pid": current["pid"], "window_id": current["window_id"]}
        activated = await self._call("bring_to_front", target)
        if activated.get("status") != "activated":
            return {"error": "Could not bring the target window to the front."}
        double = double is True or str(double).lower() == "true"
        if entry["role"] == "tab" and element.get("selected") and not double:
            return {"ok": True, "verified": True, "verification": "tab_selected", "label": element.get("label"), "already_selected": True}
        frame = element.get("frame") or {}
        if not double and ("AXPress" in (element.get("actions") or []) or frame.get("w", 0) < 3):
            await self._call("click", {**target, "element_token": element["element_token"]})
        else:
            x, y = element_center_px(frame, current["bounds"], self._scale)
            await self._call("click", {**target, "x": x, "y": y, "count": 2 if double else 1, "delivery_mode": "foreground"})
        result = {"accepted": True, "verified": False, "label": element.get("label"), "verification": "unknown"}
        # Verify tabs using selection, not a title change. Other clicks expose observations without claiming success.
        try:
            after = await self._elements(current)
            selected = self._same_control(element, after)
            if entry["role"] == "tab":
                result.update(verified=bool(selected and selected.get("selected")), verification="tab_selected")
            before_labels = {e.get("label") for e in fresh if e.get("label")}
            result["new_labels"] = [e["label"] for e in after if e.get("label") and e["label"] not in before_labels][:20]
        except DriverError:
            result["verification"] = "unavailable"
        return result

    async def select_tab(self, query: str, app: str | None = None) -> dict:
        if not query.strip():
            return {"needs_clarification": "Which existing tab should I select?"}
        result = await self.find_elements(query, "tab", app)
        if "error" in result:
            return result
        matches = result["matches"]
        if len(matches) != 1:
            choices = "; ".join(f"{m.get('label', '')[:80]} (tab {m['position']} in {m['window'][:60]})" for m in matches[:3])
            return {"needs_clarification": f"I found {choices}. Which existing tab do you mean?" if matches else "I couldn't find that existing tab. Which title should I look for?",
                    "matches": matches}
        return await self.click_element(matches[0]["id"])

    async def play_media(self, app: str | None = None) -> dict:
        self.begin_request()
        if failed := await self._focus(app):
            return failed
        window = await self._front()
        elements = await self._elements(window)
        # Deliberately narrow: a playlist, Play Store link or arbitrary text is not a transport control.
        def controls(rows: list[dict], action: str) -> list[dict]:
            labels = {action, f"{action} k", f"{action} video", f"{action} video k", f"{action} playback"}
            return [e for e in rows if e.get("role") in ROLES["button"] and _norm(e.get("label", "")) in labels]
        plays, pauses = controls(elements, "play"), controls(elements, "pause")
        if len(pauses) == 1 and not plays:
            return {"ok": True, "verified": True, "verification": "pause_control_visible", "already_playing": True}
        if len(plays) != 1 or pauses:
            return {"needs_clarification": "Which video should I play? I couldn't identify a single playback control."}
        rows = compact_elements(plays, "")
        match = self._remember(rows, elements, window, None)[0]
        result = await self.click_element(match["id"])
        if result.get("accepted"):
            after = await self._elements(window)
            result.update(verified=bool(controls(after, "pause")) and not controls(after, "play"), verification="pause_control_visible")
        return result

    async def get_dock(self) -> dict:
        raw = await asyncio.to_thread(subprocess.run, ["defaults", "export", "com.apple.dock", "-"], capture_output=True)
        return {"icons": dock_icons(plistlib.loads(raw.stdout))}

    async def force_quit(self, name: str) -> dict:
        tree = await self._call("get_accessibility_tree", {})
        app = resolve_app(name, [{**a, "running": True} for a in tree.get("apps", [])])
        if not app or not app.get("pid"):
            return {"error": f"No running app named {name!r}."}
        if app["pid"] in own_processes():
            return {"refused": f"I run inside {app['name']}, so I did not force quit it."}
        if any(w.get("pid") == app["pid"] and PAGE_TITLE in (w.get("title") or "") for w in await self._windows()):
            return {"refused": f"My control page runs inside {app['name']}, so I did not force quit it."}
        os.kill(app["pid"], signal.SIGKILL)
        return {"ok": True, "force_quit": app["name"].strip("‎ ")}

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
                    if name not in {"find_elements", "click_element", "get_dock", "get_desktop_context", "select_tab", "play_media"}:
                        self.begin_request()
                    result = await getattr(self, name)(**args)
        except DriverError as err:
            result = {"error": str(err)}
        except (TypeError, ValueError) as err:
            result = {"error": f"Bad arguments: {err}"}
        except Exception as err:  # never leave the backend waiting for a result
            result = {"error": f"Internal error: {err!r}"}
        return result, (time.perf_counter() - started) * 1000

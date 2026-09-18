#!/usr/bin/env python
"""Timed smoke test of the cua-driver calls the demo depends on.

Acts only on a Calculator window it opens itself. Before every keystroke it
checks that Calculator is still the frontmost app, and skips the step if not,
so it cannot type into or close one of your own windows. At the end it quits
Calculator and gives the focus back to the app you were in.

Run: python scripts/driver_smoke.py
"""

from __future__ import annotations

import json
import subprocess
import time

CALC = "com.apple.calculator"
rows: list[tuple[str, float, str]] = []


def call(tool: str, args: dict, label: str | None = None) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run(["cua-driver", "call", tool, json.dumps(args)], capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000
    out = p.stdout.strip()
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        data = {"text": out}
    note = "ok" if p.returncode == 0 else f"rc={p.returncode} {p.stderr.strip()[:100]}"
    if label != "-":
        rows.append((label or tool, ms, note))
    return data


def real_windows(pid: int) -> list[dict]:
    """Apps also own untitled 28 px ghost windows. Keep the real ones."""
    wins = call("list_windows", {"pid": pid}, "-").get("windows", [])
    return [w for w in wins if w.get("title") and w["bounds"]["height"] > 60]


def frontmost() -> dict | None:
    wins = call("list_windows", {"on_screen_only": True}, "-").get("windows", [])
    wins = [w for w in wins if w.get("app_name") != "Cua Driver" and w.get("z_index") is not None]
    return max(wins, key=lambda w: w["z_index"]) if wins else None


def main() -> None:
    before = frontmost()
    apps = call("get_accessibility_tree", {}, "get_accessibility_tree").get("apps", [])
    before_bundle = next((a["bundle_id"] for a in apps if before and a["pid"] == before["pid"]), None)

    pid = call("launch_app", {"bundle_id": CALC}).get("pid")
    if not pid:
        print("launch_app gave no pid")
        return
    for _ in range(20):
        wins = real_windows(pid)
        if wins:
            break
        time.sleep(0.1)
    else:
        print("Calculator window never appeared")
        return
    wid = wins[0]["window_id"]

    try:
        front = call("bring_to_front", {"pid": pid, "window_id": wid})
        print("bring_to_front:", front.get("status"), front.get("code"))
        time.sleep(0.3)
        top = frontmost()
        if not top or top["pid"] != pid:
            print("Calculator is not frontmost, stopping before any keystroke.")
            return

        call("type_text", {"text": "7*6=", "scope": "desktop"}, "type_text scope=desktop")
        time.sleep(0.3)
        state = call(
            "get_window_state",
            {"pid": pid, "window_id": wid, "include_screenshot": False},
            "get_window_state tree only",
        )
        print("display shows 42:", "42" in json.dumps(state), "| elements:", state.get("element_count"))
        filtered = call(
            "get_window_state",
            {"pid": pid, "window_id": wid, "include_screenshot": False, "query": "clear"},
            "get_window_state query",
        )
        els = filtered.get("elements") or []
        print("query 'clear' rows:", [(e.get("role"), e.get("label")) for e in els][:6])
        token = next((e.get("element_token") for e in els if e.get("element_token")), None)
        if token:
            clicked = call("click", {"pid": pid, "window_id": wid, "element_token": token}, "click element_token")
            print("click:", json.dumps(clicked)[:160])

        call("bring_to_front", {"pid": pid, "window_id": wid}, "bring_to_front (again)")
        top = frontmost()
        if top and top["pid"] == pid:
            call("hotkey", {"keys": ["cmd", "w"], "scope": "desktop"}, "hotkey cmd+w scope=desktop")
            time.sleep(0.6)
            print("Calculator windows left:", len([w for w in real_windows(pid) if w.get("is_on_screen")]))
        else:
            print("Calculator lost focus, skipped cmd+w.")
    finally:
        left = real_windows(pid)
        if left:
            call("hotkey", {"keys": ["cmd", "q"], "pid": pid, "window_id": left[0]["window_id"]}, "hotkey cmd+q pid+window")
        else:
            subprocess.run(["osascript", "-e", 'quit app "Calculator"'], capture_output=True)
        if before_bundle:
            subprocess.run(["open", "-b", before_bundle])
        report()


def report() -> None:
    print(f"\n{'call':<32}{'ms':>8}  note")
    for label, ms, note in rows:
        print(f"{label:<32}{ms:>8.0f}  {note}")


if __name__ == "__main__":
    main()

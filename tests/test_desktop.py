"""Tests for the pure helpers in server/desktop.py.

The fixtures are real cua-driver 0.28.2 output captured on the target Mac.
Each test guards a behavior that went wrong, or would go wrong, on the real desktop.
"""

from __future__ import annotations

import json
from pathlib import Path

from server.desktop import (
    PAGE_TITLE,
    best_window,
    compact_elements,
    element_center_px,
    frontmost_window,
    guard_hotkey,
    normalize_url,
    real_windows,
    resolve_app,
)

FIXTURES = Path(__file__).parent / "fixtures"
WINDOWS = json.loads((FIXTURES / "list_windows.json").read_text())["windows"]
APPS = json.loads((FIXTURES / "list_apps.json").read_text())["apps"]


def window(app: str, title: str, z: int | None, pid: int = 1, height: float = 600, on_screen: bool = True) -> dict:
    return {
        "app_name": app,
        "title": title,
        "z_index": z,
        "pid": pid,
        "window_id": z or 0,
        "is_on_screen": on_screen,
        "bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": height},
    }


def test_frontmost_is_the_highest_z_index_in_real_driver_output():
    # "close this window" must hit the window the user is looking at.
    assert frontmost_window(WINDOWS)["app_name"] == "Google Chrome"


def test_frontmost_skips_the_drivers_own_fullscreen_overlay():
    # The driver keeps a full-screen overlay window for its cursor. When it sat on
    # top, "this window" would have meant the overlay and every shortcut missed.
    windows = [window("Cua Driver", "", 99), window("Finder", "Downloads", 5)]
    assert frontmost_window(windows)["app_name"] == "Finder"


def test_ghost_windows_are_never_raised():
    # Apps own untitled 28 px windows. bring_to_front with one of those reports
    # "partial" and the app never comes to the front (seen with Calculator).
    ghost = window("Calculator", "", 110, height=28, on_screen=False)
    real = window("Calculator", "Calculator", 10)
    assert real_windows([ghost, real]) == [real]
    assert best_window([ghost, real]) is real
    assert best_window([ghost]) is None


def test_frontmost_is_none_when_stacking_order_is_unknown():
    # The driver documents z_index null as "order unknown". Guessing would act on a random window.
    assert frontmost_window([window("Finder", "Downloads", None)]) is None


def test_resolve_app_prefers_whole_word_over_substring():
    apps = [{"name": "Xcode", "bundle_id": "x"}, {"name": "Visual Studio Code", "bundle_id": "v"}]
    assert resolve_app("code", apps)["bundle_id"] == "v"


def test_resolve_app_finds_spoken_short_names_in_real_installed_apps():
    assert resolve_app("chrome", APPS)["bundle_id"] == "com.google.Chrome"
    assert resolve_app("Google Chrome", APPS)["bundle_id"] == "com.google.Chrome"


def test_resolve_app_ignores_invisible_characters_in_app_names():
    # WhatsApp's real name starts with a left-to-right mark, which broke exact matching.
    assert "whatsapp" in resolve_app("whatsapp", APPS)["name"].lower()


def test_resolve_app_returns_none_instead_of_a_wild_guess():
    assert resolve_app("definitely not an app", APPS) is None
    assert resolve_app("", APPS) is None


def test_resolve_app_prefers_the_running_copy_on_a_tie():
    apps = [{"name": "Notes", "bundle_id": "a"}, {"name": "Notes", "bundle_id": "b", "pid": 42}]
    assert resolve_app("notes", apps)["bundle_id"] == "b"


def test_guard_refuses_to_close_or_quit_the_demo_page_itself():
    page = window("Google Chrome", f"{PAGE_TITLE}", 9, pid=7)
    other_tab = window("Google Chrome", "YouTube", 8, pid=7)
    assert guard_hotkey(["cmd", "w"], page, [page, other_tab])
    # Quitting the browser that hosts the page kills the demo, even from another tab.
    assert guard_hotkey(["cmd", "q"], other_tab, [page, other_tab])


def test_guard_lets_normal_shortcuts_through():
    finder = window("Finder", "Downloads", 9, pid=3)
    assert guard_hotkey(["cmd", "w"], finder, [finder]) is None
    assert guard_hotkey(["cmd", "q"], finder, [finder]) is None
    page = window("Google Chrome", PAGE_TITLE, 9, pid=7)
    assert guard_hotkey(["cmd", "t"], page, [page]) is None


def test_element_center_matches_the_pixel_click_that_worked_on_calculator():
    # Measured: button 7 frame and window bounds below, pixel click at (68, 422) typed a 7.
    frame = {"x": 268.0, "y": 416.0, "w": 48.0, "h": 48.0}
    bounds = {"x": 258.0, "y": 229.0, "width": 230.0, "height": 408.0}
    assert element_center_px(frame, bounds, 2.0) == (68.0, 422.0)


def test_compact_elements_drops_menu_rows_and_ancestors():
    # A query for "clear" on Calculator also returned the window row and the Apple
    # menu chain. Clicking the window row failed with an accessibility error.
    elements = [
        {"element_index": 0, "role": "AXWindow", "label": "Calculator"},
        {"element_index": 4, "role": "AXButton", "label": "All Clear"},
        {"element_index": 90, "role": "AXMenuItem", "label": "Clear Menu"},
    ]
    assert compact_elements(elements, "clear") == [{"id": 4, "role": "button", "label": "All Clear"}]


def test_normalize_url_adds_https_only_when_missing():
    assert normalize_url("youtube.com") == "https://youtube.com"
    assert normalize_url("http://localhost:3000") == "http://localhost:3000"

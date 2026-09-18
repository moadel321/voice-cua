# Voice CUA

Talk to your Mac. "Open Google Chrome", "close this window", "new tab", "click Sign in".
GPT-Live-1 listens and answers by voice, `gpt-5.6-luna` picks the action, and
[cua-driver](https://github.com/trycua/cua/tree/main/libs/cua-driver) does it on the desktop.

## How it works

1. A local web page holds the microphone and speaker over WebRTC (OpenAI's recommended path for mic apps).
2. GPT-Live-1 decides by itself when you have finished talking. There is no push-to-talk and no separate turn detector. GPT-Live has no turn settings, so turn-taking is tuned only through its instructions in `server/prompts.py`.
3. When you ask for something on the computer, GPT-Live hands the request to its backend model (`gpt-5.6-luna`, Responses delegation).
4. The backend's tool calls reach this server over a sideband WebSocket. The server runs them through `cua-driver` and returns the results.
5. GPT-Live says a few words back, only after the result is in.

The backend sees ten tools: `open_app`, `switch_to_app`, `hotkey`, `press_key`, `type_text`, `scroll`, `menu`, `find_elements`, `click_element`, `get_desktop_context`. It works from the accessibility tree, never screenshots. Force quit, drag, clipboard and browser automation are not exposed.

## Setup (once)

1. cua-driver 0.28.2 with its daemon running and permissions granted:
   ```bash
   cua-driver update --apply
   ```
   ```bash
   open -n -g -a CuaDriver --args serve
   ```
   ```bash
   cua-driver permissions status
   ```
   Accessibility and Screen Recording must both say granted. If not, run `cua-driver permissions grant`.
2. Put your OpenAI key after `OPENAI_API_KEY=` in `.env`. GPT-Live is not on the free tier.
3. Install:
   ```bash
   uv sync
   ```
4. Optional, for the global mute key: System Settings > Privacy & Security > Input Monitoring, turn on the terminal app you start the server from. Restart that terminal.

## Run

```bash
uv run uvicorn server.app:app --host 127.0.0.1 --port 7300
```

Open <http://localhost:7300> in Chrome, click **Start**, allow the microphone. Then just talk.

- Use real Google Chrome. Claude's in-app browser pane blocks the microphone, so Start shows "Permission denied" there.
- No microphone handy? Type a request in the box under the mute button. It goes straight to the backend.
- **Mute:** the big button, or tap **Right Option** anywhere. Tap again to unmute. While muted, the microphone track is switched off in the browser, so no audio leaves the Mac.
- **Stop:** closes the session, which also stops any backend work still queued.
- The session closes by itself after 10 minutes without speech. Click Start or tap Right Option to reconnect.
- "Close this window" will not close the Voice CUA page, and "quit" will not quit the browser that hosts it.

Things to try: open Google Chrome, close this window, switch to Finder, new tab, open youtube.com in Chrome, scroll down, minimize this, make it full screen, type hello world, quit Safari, click the Wi-Fi button in System Settings, File > New Window, what apps are open?

## Check it

```bash
uv run pytest
```

Unit tests for the driver helpers, on real captured driver output.

```bash
uv run python scripts/smoke.py
```

End-to-end without a microphone: starts a real GPT-Live session, checks mute and unmute, sends typed requests to the backend and runs them on Calculator only. Turn-taking needs a real voice and is not covered.

```bash
uv run python scripts/bench.py
```

Latency per voice request from `logs/events.jsonl`: end of speech to tool call, to action done, to the spoken reply.

## Measured on this Mac (cua-driver 0.28.2, macOS 27)

| Step | Time |
|---|---|
| Keyboard shortcut (close window, new tab) | about 40-50 ms |
| Switch to an app that is already open | about 190 ms |
| Open an app that is not running | about 2 s, mostly macOS starting the app |
| Find a button in the front window | about 150-250 ms |
| Click it | about 130 ms |

The driver's own "click by element id" route took about 2.5 s per click (a fixed wait inside the driver, cua issue #3928), so clicks go to the center of the element's frame instead.

Voice to action, measured 2026-09-19 from Cairo with a synthesized spoken question fed through the real WebRTC path (3 runs, `gpt-5.6-luna`, effort none):

| From the end of speech to | Time |
|---|---|
| GPT-Live hands the request to the backend | 964 / 1146 / 1255 ms |
| The tool call arrives and the action starts | 1532 / 1655 / 1810 ms |

About 1 s of that is GPT-Live deciding the turn is over, which has no setting. `scripts/bench.py` shows the same numbers for your own spoken requests.

## Cost and privacy

- $0.05 per connected minute, billed per second, muted time included. The backend model is billed per token on top.
- While unmuted, your microphone audio goes to OpenAI. The backend also receives app names, window titles and, for click-by-name, the matching button labels from the front window. Mute before working on anything sensitive.
- Everything the session sends and receives, except audio, is logged in `logs/events.jsonl`.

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

The backend exposes desktop tools including: `open_app`, `switch_to_app`, `hotkey`, `press_key`, `type_text`, `scroll`, `menu`, `find_elements`, `click_element`, `select_tab`, `play_media`, `get_desktop_context`. It works from the accessibility tree, never screenshots. Drag, clipboard and browser automation are not exposed.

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

## The local version (no GPT-Live)

Built for speed: nothing waits for a cloud model to decide that you stopped talking.

| Step | What does it | Where |
|---|---|---|
| Hear | NVIDIA Parakeet Unified 0.6B (CoreML), the copy VoiceInk already keeps in `~/Library/Application Support/FluidAudio/Models`. Nothing is downloaded | this Mac, Neural Engine, through the Swift helper in `ears/` |
| Notice you stopped | Silero voice-activity model plus two timers (`FAST_SILENCE_MS`, `SAFE_SILENCE_MS`) | this Mac |
| Decide | `qwen-3.8-27b` with thinking off | Cerebras (or Groq, or LM Studio: three lines in `.env`) |
| Act | cua-driver, the shared desktop tools | this Mac |

Safe lane: work starts after 300 ms of silence. Harmless actions (open or switch app, tab number, new tab, scroll) run at once. Anything that could lose work (close, quit, type, click, any other shortcut) waits until the silence reaches 700 ms, and is dropped if you start talking again. The model also answers WAIT for a sentence that is clearly unfinished.

Build the helper once (fetches the FluidAudio Swift source, no models):

```bash
cd ears && swift build -c release
```

Put your Cerebras key after `LLM_API_KEY=` in `.env`, then:

```bash
uv run python -m local.app
```

Just talk. Tap Right Option to mute. Routine action acknowledgments stay silent. Answers to questions, failures, and requests for clarification are spoken (`--no-voice` keeps it silent). The terminal shows what it heard and did.

The voice is Kokoro-82M through MLX, from the Hugging Face cache (`prince-canuma/Kokoro-82M`, nothing is downloaded at run time). It loads in about 3 s in the background and then needs about 100 ms before the first sound. `TTS_VOICE` (default `af_heart`) and `TTS_SPEED` (default `1.1`) in `.env` change it. Until it is loaded, or if it fails, the macOS voice speaks.

The microphone goes through the `ears` helper with macOS echo cancellation, so a video playing on this Mac is not heard as a request. Rebuild the helper after pulling (`cd ears && swift build -c release`). `ECHO_CANCEL=0` in `.env` gives the plain microphone.

Try it without a microphone and without touching the desktop:

```bash
uv run python -m local.app --dry-run --say "Open Google Chrome" "Close this window"
```

Every launch writes one file in `logs/runs/`, named by its start time. For each thing it heard it holds the text, the timings, what the model thought, and the action it chose or why there was none. The same records go to `logs/local_events.jsonl` as one line each.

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

## Regression checks and outcome reporting

```bash
uv run python scripts/replay_local.py
```

This calls the configured local-version LLM with synthetic UI fixtures. It never connects to
cua-driver or uses the microphone, but it does incur model API usage. It covers missing targets,
existing and ambiguous tabs, corrections, repeated clicks, playback, and spoken information.
Use `--case weather_answer` for one case; results go to `logs/replays/latest.json`.
It requires the development dependencies installed by `uv sync`.

- A nonempty search with no matching controls returns an empty list. An explicitly empty query lists controls. Arabic and other Unicode labels remain searchable.
- Click IDs belong to the latest lookup, expire after 30 seconds, and are invalidated by a new request or action. Clicks refresh the target and reject changed window context.
- `select_tab` searches existing tabs across the app's windows. Multiple matches ask for clarification; a miss never creates a page.
- `play_media` requires an identifiable Play/Pause control. It never guesses Space from a page title; an explicit keyboard request still works. Unsupported or localized controls may need clarification.
- Local replies use separate execution status and reply purpose. Routine action acknowledgments are silent; explicit English questions and read requests can produce spoken information. This speech guard is not a general multilingual intent parser.
- `completed` means the implemented tool-specific checks passed (such as app activation or selected tab). Generic clicks and navigation can remain `unverified`; driver acceptance is not task completion. A Pause control is a playback UI indicator, not an audio/video measurement.
- Run logs distinguish first-tool start, last-tool return, and verified completion. The legacy JSON field `voice_end_to_action_ms` is retained as a first-tool-start measurement; it includes lookups and is not total task latency.

The local microphone is still ignored while TTS speaks; these changes do not implement voice interruption.
Unit tests verify controller safeguards, and model replays test decisions with fake UI state. Neither proves success on a real desktop.

## Measured on this Mac (cua-driver 0.28.2, macOS 27)

| Step | Time |
|---|---|
| Keyboard shortcut (close window, new tab) | about 40-50 ms |
| Switch to an app that is already open | about 190 ms |
| Open an app that is not running | about 2 s, mostly macOS starting the app |
| Find a button in the front window | about 150-250 ms |
| Click it | lands after about 1.5 s, the call returns after about 2.5 s |

Shortcuts land at once. Clicks are slow inside the driver (cua issue #3928), so the backend is told to use a shortcut whenever one exists, for example cmd+3 for the third tab. The fast background pixel click was dropped: Chrome's tab strip silently ignored it.

## How the control layer works

- The backend model never sees the screen. It gets text only: the front app and window title, the running apps, and, when it asks, a list of controls from the front window's accessibility tree (role, label, position).
- It acts through desktop tools. Keys, typing, scrolling and menus go to whatever app is in front. Clicks go to a control it found first with `find_elements`.
- A shortcut result carries the window title before and after, so the model can tell that a tab or window really changed instead of assuming it.
- `find_elements` with role `tab` lists the browser's own tabs left to right and marks the active one. Radio buttons inside the page (YouTube's filter chips) are left out.
- What it cannot do: anything that is not in the accessibility tree, such as canvas apps, games, video, or reading page content in detail. There are no screenshots in this version.

## Where the time goes (measured 2026-09-19)

| Stage | Time | Can it be tuned? |
|---|---|---|
| GPT-Live notices you stopped and hands the request to the backend | 0.9-2.1 s on the same synthesized clip, 1.5-2.7 s on real speech | No setting exists. A more eager prompt made no difference |
| The backend model picks the tool | 0.35-0.7 s | `priority` tier was accepted but was not faster |
| Every extra tool step | about 0.8 s | Yes: tools take an `app`, so "new tab in Chrome" is one step, not two |
| The Mac action | shortcut 0.05 s, switch app 0.2 s, click about 1.5 s | Shortcuts are preferred |
| Network from Cairo to OpenAI's edge | 0.02 s | Not a factor |

Measure a change with synthesized speech, nothing on the desktop is touched:

```bash
uv run python scripts/voice_bench.py --runs 3
```

Check a prompt change without touching the desktop:

```bash
uv run python scripts/dry_run.py "open the third tab in Chrome"
```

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

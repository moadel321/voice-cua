# Repository Guidelines

## Project Structure & Module Organization

- `server/`: FastAPI/WebRTC service (`app.py`), shared desktop tools (`desktop.py`), and voice instructions (`prompts.py`).
- `local/`: endpoint detection, model orchestration, speech output, and logging; reuses `server/desktop.py`.
- `ears/`: Swift microphone capture and CoreML transcription; sources in `Sources/ears/`.
- `static/index.html`: browser interface and client-side audio handling.
- `tests/`: Python regression tests; `tests/fixtures/` contains captured cua-driver JSON.
- `scripts/`: smoke checks, prompt dry runs, and latency benchmarks. Generated logs belong in ignored `logs/`.

## Build, Test, and Development Commands

Use Python 3.12 and `uv`; run from the repository root.

- `uv sync`: install dependencies.
- `uv run uvicorn server.app:app --host 127.0.0.1 --port 7300`: serve the browser app locally.
- `(cd ears && swift build -c release)`: rebuild the Swift helper.
- `uv run python -m local.app`: start the local speech pipeline.
- `uv run pytest`: run unit tests.
- `uv run python scripts/dry_run.py "open the third tab in Chrome"`: inspect model behavior without desktop actions; requires API access.
- `uv run python scripts/smoke.py`: exercise a real cloud session and Calculator actions; incurs API usage and requires the driver.
- `uv run python scripts/bench.py`: summarize recorded voice latency.

## Coding Style & Naming Conventions

Follow existing four-space indentation. Use Python `snake_case` for functions/modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Keep type annotations on interfaces and use `async`/`await` for asynchronous orchestration. Match surrounding Swift and inline JavaScript conventions. No formatter or linter is configured; avoid unrelated formatting changes.

## Testing Guidelines

Use pytest and pytest-asyncio (automatic asyncio mode). Name files `test_*.py` and functions `test_<behavior>`. Prefer fixtures and fake model/desktop clients for deterministic tests. Cover action guards, interrupted speech, and driver parsing when changing those behaviors. No coverage threshold is configured. Run the relevant tests, then the full suite; unit tests do not validate live voice turn-taking.

## Commit & Pull Request Guidelines

There is no commit history yet. Use concise imperative subjects, such as `Fix interrupted speech cancellation`. Keep changes focused. PRs should explain behavior changes, validation performed, configuration effects, and linked issues where applicable. Include screenshots for browser UI changes.

## Security & Configuration

Copy `.env.example` to `.env` and configure only the providers needed. Never commit credentials or runtime logs, which can contain transcripts and window titles. Preserve desktop action guards and silence gates. Live operation requires cua-driver permissions; local transcription also needs the cached models described in `README.md`.

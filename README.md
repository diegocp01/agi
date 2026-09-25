# Terminal "Baby AGI" (Always-On Agent)

A minimal terminal-based, always-on agent that calls OpenAI's Responses API in a loop, keeps simple memory, shows "thoughts" vs "message" in the terminal, accepts live user input, and stops after a set duration (default: 5 minutes).

## Quickstart

# INPUT
Input for the workflow: 3articles.txt

# Start
-In the Terminal: Install the required dependencies:
Create a virtual enviroment like this ->
```bash
python3 -m venv .venv
```
If your IDE asks you to create a python ENV click YES

-Then in the terminal paste this (This activates the enviroment): 
```bash
source .venv/bin/activate
```

-Now you will install the openai agents sdk and other frameworks needed
-(The frameworks are listed in the requirements file)
```bash
pip install -r requirements.txt
```
 
Then set your API key in your shell (do not hardcode it in files)
```bash
export OPENAI_API_KEY=1234
```

4) Run for 5 minutes (default), idle tick every 5s:
```
python alive_agent.py --minutes 5 --tick 5 --model gpt-4o-mini
```

- Interact any time by typing.
- Commands: `/stop`, `/status`, `/help`.

## Smarter Session Controls

- `/goal <text>`: set or change the session goal.
- `/note <text>`: add a persistent note to memory.
- `/forget [n]`: remove `n` recent working memory items.
- `/tick <seconds>`: adjust the idle tick dynamically.
- `/extend <minutes>`: extend the session runtime.
- `/export [path]`: export session JSON (default `.memory/export.json`).

Memory auto-persists to `.memory/session.json`. Working memory is summarized periodically for better continuity.

## Terminal View Options
- `--no-color`: disable ANSI colors if your terminal doesn’t support them.
- `--no-spinner`: hide the thinking spinner between cycles.
- `--compact`: reduce borders and extra headings for tighter logs.

## What it does
- Maintains state with Responses API via `previous_response_id` so the model remembers context during the run.
- Prints a spinner while the model is "thinking".
- Enforces a simple two-line format per response:
  - `THOUGHTS: <internal note>`
  - `MESSAGE: <outward message>`
- Accepts user input at any time; inputs are sent on the next loop iteration.
- Works with reasoning models (GPT-5, o-series) as well as classic ones: it asks for low reasoning effort and
  drops any request option a model doesn't support. See `MODEL_COMPATIBILITY_FIX.md`.
- Stops after N minutes (or `/stop`).

## Awakening Behavior
- On the first cycle the agent acknowledges it just came alive in this terminal, notes its finite lifespan, and states an immediate intent in a single outward sentence.
- Subsequent cycles maintain embodied, non-assistant narration in first person and avoid generic "I can help" phrasing.

## Notes
- Costs: This will make frequent API calls; monitor your usage.
- To change timing, use `--tick` (seconds between cycles). Lower values = more calls.
- To extend beyond 5 minutes, change `--minutes`.

## Next ideas
- Switch to streaming output events and render token-by-token.
- Persist memory to disk between runs.
- Add tool use (web/file search) with `tools=[{"type": "web_search"}]`.
- Add structured state updates with JSON for longer-lived memory.

## Web UI (Flask)

Run a simple browser UI that streams thoughts and messages.

1) Install Flask (in the same env):
```
pip install Flask
```

2) Export your API key (no hardcoding):
```
export OPENAI_API_KEY=your_real_key_here
```

3) Start the server:
```
python webapp/app.py
```

4) Open http://localhost:5001 and start a session.

Notes:
- The web app uses Server-Sent Events (SSE) to stream updates.
- Use slash commands in the input: `/goal`, `/note`, `/forget`, `/tick`, `/extend`, `/stop`.
- The server only listens on this machine, because there is no login and every session spends your API key.
  Set `HOST=0.0.0.0` to open it to your network, `PORT` to change the port, or `FLASK_DEBUG=1` for Flask's
  debugger (never together with `HOST=0.0.0.0`).
- A session's remaining time is capped at 60 minutes, both when it starts and after `/extend`.

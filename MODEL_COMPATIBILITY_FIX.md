# Model Compatibility Fix

## Problem
With GPT-5, the web app stopped with:
```
[error] No usable text returned by the model.
```

## Root cause
GPT-5 is a reasoning model. Its hidden reasoning tokens count toward `max_output_tokens`, and the agent
allowed only 220 (its retries allowed even fewer). The model could spend the whole budget on reasoning and
come back `incomplete`, with no visible text.

An earlier fix treated this as a parsing problem. It added more ways to extract text, a fallback to the Chat
Completions API and extra retries, none of which change the token budget. Those have been removed.

A second problem hid behind it: structured output was requested with `response_format`, which the Responses
API doesn't accept. The SDK rejected it before sending anything, and the code quietly retried without it, so
the JSON schema was never used.

## How it works now
Every tick goes through `request_tick()` in `alive_agent.py`, which both the CLI and the web app use:
- It asks for low reasoning effort (`REASONING_EFFORT`) with a 1024-token budget (`MAX_OUTPUT_TOKENS`).
- It requests structured output via `text.format` with a JSON schema, so replies parse reliably.
- If a model rejects one of those options (classic models reject `reasoning`; some older ones reject JSON
  schemas), it drops that option for the rest of the session and retries. Without a schema, it parses
  `THOUGHTS:` and `MESSAGE:` lines instead.
- If a reply is still empty, it says why, for example `model reply was cut off (max_output_tokens)`.
- Errors that retrying can't fix (bad API key, unknown model) stop the session. The web app also stops after
  3 failed ticks in a row.

## Checking a model
Start a short session with it, in the terminal or the web app. The first tick either works or shows why it
didn't.

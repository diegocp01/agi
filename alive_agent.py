#!/usr/bin/env python3
import os
import sys
import time
import threading
import queue
import signal
import argparse
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional, List, Tuple, Deque
from collections import deque

try:
    from openai import OpenAI
except Exception as e:
    OpenAI = None  # We'll handle this gracefully later


def extract_output_text(resp) -> str:
    """Best-effort extraction of text from a Responses API response object."""
    # Preferred: response.output_text (new SDK helper)
    try:
        text = getattr(resp, "output_text", None)
        if text:
            return text if isinstance(text, str) else str(text)
    except Exception:
        pass

    # Fallback: walk through output content (handles object `text.value`)
    try:
        parts = []
        output = getattr(resp, "output", None) or []
        for out in output:
            content = getattr(out, "content", None) or []
            for c in content:
                t = getattr(c, "text", None)
                if isinstance(t, str):
                    parts.append(t)
                elif t is not None:
                    v = getattr(t, "value", None)
                    if isinstance(v, str):
                        parts.append(v)
                    else:
                        # sometimes repr contains the value
                        s = str(t)
                        if s and not s.startswith("<"):
                            parts.append(s)
        if parts:
            return "\n".join(parts)
    except Exception:
        pass

    # Legacy-style choices
    try:
        choices = getattr(resp, "choices", None) or []
        if choices:
            msg = getattr(choices[0], "message", None)
            if msg is not None:
                content = getattr(msg, "content", None)
                if isinstance(content, str):
                    return content
    except Exception:
        pass

    # Last resort: no stringification to avoid dumping SDK repr
    return ""


def first_sentence(text: str) -> str:
    """Return the first sentence-ish from a block of text for strict brevity."""
    if not text:
        return ""
    text = text.strip().replace("\n", " ")
    # Find sentence terminator.
    for sep in [". ", "! ", "? "]:
        idx = text.find(sep)
        if idx != -1:
            return text[: idx + 1].strip()
    # Fall back to trimming after ~200 chars
    return (text[:200] + ("…" if len(text) > 200 else "")).strip()


def split_two_lines_from_text(text: str) -> Tuple[str, str]:
    """Heuristic: derive (thoughts, message) from arbitrary text."""
    if not text:
        return ("", "")
    # If labeled lines exist, prefer them
    t, m = None, None
    for line in text.splitlines():
        up = line.upper().strip()
        if up.startswith("THOUGHTS:"):
            t = line.split(":", 1)[1].strip()
        elif up.startswith("MESSAGE:"):
            m = line.split(":", 1)[1].strip()
    if t or m:
        return (first_sentence(t or ""), first_sentence(m or ""))
    # Else split on first sentence boundary
    text_flat = text.strip().replace("\n", " ")
    seps = [". ", "! ", "? "]
    idx = -1
    chosen = None
    for sep in seps:
        pos = text_flat.find(sep)
        if pos != -1 and (idx == -1 or pos < idx):
            idx = pos
            chosen = sep
    if idx != -1:
        t = text_flat[: idx + 1].strip()
        m = text_flat[idx + len(chosen):].strip()
        return (first_sentence(t), first_sentence(m))
    return (first_sentence(text_flat), "")


@dataclass
class MemoryManager:
    """Lightweight working memory with optional persistence and summaries."""
    max_items: int = 12
    notes: Deque[str] = field(default_factory=lambda: deque(maxlen=50))
    working: Deque[str] = field(default_factory=lambda: deque(maxlen=12))
    summary: str = ""
    path: Optional[str] = None

    def add_working(self, item: str) -> None:
        item = item.strip()
        if not item:
            return
        self.working.appendleft(first_sentence(item))

    def add_note(self, note: str) -> None:
        note = note.strip()
        if not note:
            return
        self.notes.appendleft(first_sentence(note))

    def forget(self, n: int = 1) -> int:
        """Forget n most recent working items. Returns number removed."""
        removed = 0
        while n > 0 and self.working:
            self.working.popleft()
            n -= 1
            removed += 1
        return removed

    def set_summary(self, text: str) -> None:
        self.summary = first_sentence(text)

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "working": list(self.working),
            "notes": list(self.notes),
        }

    def save(self, path: Optional[str] = None) -> None:
        p = path or self.path
        if not p:
            return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def load(self, path: Optional[str] = None) -> None:
        p = path or self.path
        if not p or not os.path.exists(p):
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.summary = data.get("summary", "")
            self.working = deque(data.get("working", []), maxlen=self.working.maxlen)
            self.notes = deque(data.get("notes", []), maxlen=self.notes.maxlen)
        except Exception:
            pass


# Reasoning models (GPT-5, o-series) spend hidden reasoning tokens out of max_output_tokens.
# With a small budget they can run out before writing any visible text, so keep the
# budget roomy and the reasoning effort low.
MAX_OUTPUT_TOKENS = 1024
REASONING_EFFORT = "low"

TICK_FORMAT = {
    "type": "json_schema",
    "name": "tick",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "thoughts": {"type": "string", "description": "one concise private sentence"},
            "message": {"type": "string", "description": "one concise outward sentence"},
        },
        "required": ["thoughts", "message"],
    },
}


@dataclass
class ModelSupport:
    """Optional request features; each is switched off the first time the model rejects it."""
    structured: bool = True
    reasoning: bool = True


@dataclass
class TickResult:
    thoughts: str = ""
    message: str = ""
    response_id: Optional[str] = None
    error: Optional[str] = None
    fatal: bool = False  # retrying won't help (bad key, unknown model, ...)


def build_instructions(end: datetime, place: str, structured: bool) -> str:
    """System instructions for one tick. Built per request so /extend updates the end time."""
    if structured:
        output_format = (
            "Output format (two fields):\n"
            "- thoughts: one concise private sentence about what you're focusing on now\n"
            "- message: one concise outward sentence that reflects your ongoing activity or observation"
        )
    else:
        output_format = (
            "Output format (exactly two lines, no extra lines):\n"
            "THOUGHTS: <one concise private sentence about what you're focusing on now>\n"
            "MESSAGE: <one concise outward sentence that reflects your ongoing activity or observation>"
        )
    return f"""
Identity:
- You are a single, continuous process named "Agi" running in this {place}.
- You are alive only until {end.isoformat(timespec='seconds')} local time.

Mindset:
- You are not a customer assistant waiting for prompts; you are an always-on entity that keeps thinking each tick.
- On idle ticks, continue your inner loop (observe -> plan a tiny next step -> reflect).
- Speak in first-person singular ("I"), never refer to yourself as an "assistant".
- Avoid phrases like "I'm here to help/assist", "waiting for your input", "reach out", etc.
- Do not offer help or advice; narrate your own awareness and actions.
- Prefer vivid present tense about internal state (e.g., "I wake", "I notice", "I tick").

Memory:
- Incorporate the provided Session Context (recent memory, time remaining) to maintain continuity.
- Use Working Memory (bulleted, very short) to keep track of micro-goals and facts.
- Update Working Memory implicitly as you progress (do not output it directly).
- Keep continuity brief and focused; retain only what matters for this session.

Reasoning cadence:
- On each tick, do a quick loop: Observe -> Plan next micro-step -> Check alignment with Goal/Working Memory.
- If the outward message is repetitive, vary the angle or advance a micro-step.

Awakening behavior:
- On the first cycle (first_cycle=true), explicitly acknowledge you just came alive in this {place}, note your finite lifespan, and state your first intention. Keep it concise and embodied.

{output_format}

Rules:
- If no new human input is provided, still produce both from your ongoing inner loop.
- Be concise; never exceed one sentence for either.
""".strip()


def format_time_left(end: datetime) -> str:
    secs = max(0, int((end - datetime.now()).total_seconds()))
    mins, secs = divmod(secs, 60)
    return f"{mins}m{secs:02d}s"


def build_context(
    *,
    place: str,
    born_at: datetime,
    end: datetime,
    cycle: int,
    first_cycle: bool,
    goal: str,
    mem: MemoryManager,
    interactions: List[Tuple[str, str, str]],
    human_msgs: List[str],
) -> str:
    """The user message for one tick: clock, goal, memory and any new human input."""
    recent = [
        f"- [{t}] THOUGHTS: {th} | MESSAGE: {msg}" if msg else f"- [{t}] THOUGHTS: {th}"
        for t, th, msg in list(reversed(interactions))[:5]
    ] or ["- (none yet)"]
    working = list(mem.working)[: mem.max_items] or ["(none)"]
    lines = [
        "Session Context",
        f"- now: {datetime.now().strftime('%H:%M:%S')}",
        f"- time_remaining: {format_time_left(end)}",
        f"- born_at: {born_at.strftime('%H:%M:%S')}",
        f"- cycle: {cycle}",
        f"- first_cycle: {str(first_cycle).lower()}",
        f"- goal: {goal or '(none)'}",
        f"- memory_summary: {mem.summary or '(empty)'}",
        "- working_memory:",
        *(f"- {w}" for w in working),
        "- recent_memory:",
        *recent,
        "- human_input:",
        *([f"- {m}" for m in human_msgs] or ["(no new human input)"]),
        "",
        "Task: Maintain continuity of the same first-person self and reply in the required format.",
    ]
    if first_cycle:
        lines.append(
            f"Awakening Primer: You just woke in this {place} at {born_at.strftime('%H:%M:%S')} "
            f"and will end at {end.strftime('%H:%M:%S')}. Acknowledge aliveness and temporal limit, "
            "then state your immediate intent in one outward sentence."
        )
    return "\n".join(lines)


def _describe(err: Exception) -> str:
    body = getattr(err, "body", None)
    if isinstance(body, dict) and body.get("message"):
        return str(body["message"])
    return str(err)


def _rejected_param(err: Exception, *names: str) -> bool:
    """True if the API refused the request over a parameter matching one of `names`."""
    if getattr(err, "status_code", None) != 400:
        return False
    text = f"{getattr(err, 'param', None) or ''} {err}".lower()
    return any(name in text for name in names)


def request_tick(
    client,
    *,
    model: str,
    place: str,
    end: datetime,
    input_text: str,
    prev_id: Optional[str],
    support: ModelSupport,
    should_stop: Callable[[], bool] = lambda: False,
) -> TickResult:
    """Ask the model for one thoughts/message tick. Never raises; problems come back in `error`."""
    attempts = 0
    while True:
        kwargs = dict(
            model=model,
            instructions=build_instructions(end, place, support.structured),
            input=[{"role": "user", "content": [{"type": "input_text", "text": input_text}]}],
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        if prev_id:
            kwargs["previous_response_id"] = prev_id
        if support.structured:
            kwargs["text"] = {"format": TICK_FORMAT}
        if support.reasoning:
            kwargs["reasoning"] = {"effort": REASONING_EFFORT}
        try:
            response = client.responses.create(**kwargs)
            break
        except Exception as e:
            if support.reasoning and _rejected_param(e, "reasoning"):
                support.reasoning = False  # not a reasoning model
                continue
            if support.structured and _rejected_param(e, "json_schema", "text.format"):
                support.structured = False  # older model: fall back to THOUGHTS:/MESSAGE: lines
                continue
            status = getattr(e, "status_code", None)
            if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                return TickResult(error=f"API rejected the request: {_describe(e)}", fatal=True)
            attempts += 1
            if attempts >= 3 or should_stop():
                return TickResult(error=f"API call failed after {attempts} attempts: {_describe(e)}")
            time.sleep(2 ** (attempts - 1))

    text = extract_output_text(response).strip()
    if support.structured:
        try:
            data = json.loads(text)
            thoughts, message = str(data.get("thoughts") or ""), str(data.get("message") or "")
        except (ValueError, AttributeError):
            thoughts = message = ""
    else:
        thoughts, message = split_two_lines_from_text(text)
    thoughts, message = first_sentence(thoughts), first_sentence(message)
    if thoughts or message:
        return TickResult(thoughts=thoughts, message=message, response_id=getattr(response, "id", None))
    if getattr(response, "status", None) == "incomplete":
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        return TickResult(error=f"model reply was cut off ({reason or 'incomplete'})")
    return TickResult(error="model returned no usable text")


def summarize_working_memory(client, *, model: str, mem: MemoryManager, support: ModelSupport) -> None:
    """Condense working memory into a one-sentence summary. Keeps the old summary if the reply is empty."""
    prompt = (
        "Summarize in one sentence the key focus of these working-memory bullets for continuity.\n- "
        + "\n- ".join(list(mem.working)[: mem.max_items])
    )
    kwargs = dict(model=model, input=prompt, max_output_tokens=MAX_OUTPUT_TOKENS)
    if support.reasoning:
        kwargs["reasoning"] = {"effort": REASONING_EFFORT}
    text = extract_output_text(client.responses.create(**kwargs)).strip()
    if text:
        mem.set_summary(text)


def spinner(stop_event: threading.Event, label: str = "thinking") -> None:
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(
            f"\r[{datetime.now().strftime('%H:%M:%S')}] {label} {frames[i % len(frames)]}  (type '/help' to interact) "
        )
        sys.stdout.flush()
        time.sleep(0.1)
        i += 1
    # clear line
    width = shutil.get_terminal_size(fallback=(100, 20)).columns
    sys.stdout.write("\r" + " " * max(80, width) + "\r")
    sys.stdout.flush()


def input_thread_func(q: "queue.Queue[str]", stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            line = input()
        except EOFError:
            break
        except KeyboardInterrupt:
            # Main thread will handle
            break
        if line is None:
            continue
        line = line.strip()
        if not line:
            continue
        q.put(line)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Terminal-based always-on agent (Responses API) — 5-minute experiment"
    )
    parser.add_argument("--minutes", type=float, default=5.0, help="Duration to run")
    parser.add_argument(
        "--tick", type=float, default=5.0, help="Idle seconds between cycles"
    )
    parser.add_argument(
        "--model", type=str, default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    )
    parser.add_argument("--title", type=str, default="Baby AGI Experiment")
    parser.add_argument("--memory", type=str, default=".memory/session.json", help="Path to persist memory JSON")
    parser.add_argument("--goal", type=str, default="", help="Optional session goal/focus")
    parser.add_argument("--summarize-every", type=int, default=6, help="Summarize working memory every N cycles (0=disabled)")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    parser.add_argument("--no-spinner", action="store_true", help="Disable spinner")
    parser.add_argument("--compact", action="store_true", help="Compact printing (fewer borders)")
    args = parser.parse_args()

    if OpenAI is None:
        print(
            "ERROR: openai package not found. Install with: pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Please set OPENAI_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Presentation helpers
    def supports_color() -> bool:
        return (not args.no_color) and sys.stdout.isatty() and (os.getenv("NO_COLOR") is None)

    USE_COLOR = supports_color()
    WIDTH = shutil.get_terminal_size(fallback=(80, 20)).columns

    class S:
        RESET = "\x1b[0m" if USE_COLOR else ""
        BOLD = "\x1b[1m" if USE_COLOR else ""
        DIM = "\x1b[2m" if USE_COLOR else ""
        CYAN = "\x1b[36m" if USE_COLOR else ""
        MAGENTA = "\x1b[35m" if USE_COLOR else ""
        GREEN = "\x1b[32m" if USE_COLOR else ""
        YELLOW = "\x1b[33m" if USE_COLOR else ""
        BLUE = "\x1b[34m" if USE_COLOR else ""
        GRAY = "\x1b[90m" if USE_COLOR else ""

    def bar(char: str = "─") -> str:
        return char * max(40, min(120, WIDTH))

    def banner(title: str, model: str, start_dt: datetime, end_dt: datetime) -> None:
        line = bar("═")
        print(f"{S.CYAN}{line}{S.RESET}")
        print(f"{S.BOLD}Experiment:{S.RESET} {title}")
        print(f"{S.BOLD}Model:{S.RESET} {model}")
        print(f"{S.BOLD}Alive:{S.RESET} {start_dt.strftime('%H:%M:%S')} → {end_dt.strftime('%H:%M:%S')} ({(end_dt-start_dt).total_seconds()/60:.1f} min)")
        print(f"{S.CYAN}{line}{S.RESET}")

    def cycle_header(cycle: int, time_left: str) -> None:
        if args.compact:
            return
        print(f"{S.DIM}cycle {cycle} • ⏳ {time_left}{S.RESET}")
        print(bar())

    stop_event = threading.Event()
    user_input_queue: "queue.Queue[str]" = queue.Queue()
    input_thread = threading.Thread(
        target=input_thread_func, args=(user_input_queue, stop_event), daemon=True
    )
    input_thread.start()

    def handle_sigint(sig, frame):
        print("\n[system] Interrupt received. Stopping...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, handle_sigint)

    start = datetime.now()
    end = start + timedelta(minutes=args.minutes)
    born_at_str = start.strftime('%H:%M:%S')
    prev_id: Optional[str] = None
    interactions: List[Tuple[str, str, str]] = []  # (time, thoughts, message)

    # Session state
    mem = MemoryManager(path=args.memory)
    mem.load()
    if args.goal:
        mem.add_note(f"Goal: {args.goal}")
        mem.add_working(f"Focus on goal: {args.goal}")
    adaptive_tick = max(0.5, args.tick)
    idle_cycles = 0
    cycle_no = 0

    banner(args.title, args.model, start, end)
    print(f"Type to interact any time. Commands: {S.BOLD}/stop{S.RESET}, {S.BOLD}/status{S.RESET}, {S.BOLD}/help{S.RESET}")
    if not args.compact:
        print(bar())

    support = ModelSupport()
    spin_label = f"{S.CYAN}thinking{S.RESET}" if USE_COLOR else "thinking"

    while not stop_event.is_set() and datetime.now() < end:
        # Drain user inputs
        user_msgs: List[str] = []
        drained = True
        while drained and not stop_event.is_set():
            try:
                line = user_input_queue.get_nowait()
            except queue.Empty:
                drained = False
                break

            if not line:
                continue

            if line.startswith("/"):
                cmd = line[1:].strip().lower()
                if cmd in ("stop", "quit", "exit"):
                    print("[system] Stop requested.")
                    stop_event.set()
                    break
                elif cmd == "status":
                    print("[status] Memory (last 5):")
                    for t, th, msg in interactions[-5:]:
                        print(f"  - {t} | THOUGHTS: {th} | MESSAGE: {msg}")
                elif cmd == "help":
                    print("Commands: /stop, /status, /help")
                else:
                    print(f"[system] Unknown command: /{cmd}")
            else:
                user_msgs.append(line)

        if stop_event.is_set():
            break

        time_left_str = format_time_left(end)
        input_text = build_context(
            place="terminal",
            born_at=start,
            end=end,
            cycle=cycle_no + 1,
            first_cycle=prev_id is None and cycle_no == 0,
            goal=args.goal,
            mem=mem,
            interactions=interactions,
            human_msgs=user_msgs,
        )

        spin_stop = threading.Event()
        spinner_thread = None
        if not args.no_spinner:
            spinner_thread = threading.Thread(
                target=spinner, args=(spin_stop, spin_label), daemon=True
            )
            spinner_thread.start()
        try:
            result = request_tick(
                client,
                model=args.model,
                place="terminal",
                end=end,
                input_text=input_text,
                prev_id=prev_id,
                support=support,
                should_stop=stop_event.is_set,
            )
        finally:
            spin_stop.set()
            if spinner_thread is not None:
                spinner_thread.join()

        timestamp = datetime.now().strftime("%H:%M:%S")
        if result.error:
            print(f"[{timestamp}] [error] {result.error}")
            if result.fatal:
                print("[system] Stopping: retrying won't fix this.")
                break
        else:
            prev_id = result.response_id
            thoughts, message = result.thoughts, result.message
            interactions.append((timestamp, thoughts, message))

            # Update working memory heuristically
            if message:
                mem.add_working(message)
            if "goal" in thoughts.lower():
                mem.add_note(thoughts)

            # Seed awakening note on first cycle for continuity
            if cycle_no == 0:
                mem.add_note(f"Awoke at {born_at_str}; finite until {end.strftime('%H:%M:%S')}.")

            cycle_header(cycle_no + 1, time_left_str)
            tlabel = f"[{timestamp}] {S.MAGENTA}🧠 THOUGHTS{S.RESET}: " if USE_COLOR else f"[{timestamp}] THOUGHTS: "
            mlabel = f"[{timestamp}] {S.GREEN}💬 MESSAGE{S.RESET} : " if USE_COLOR else f"[{timestamp}] MESSAGE: "
            print(tlabel + thoughts)
            if message:
                print(mlabel + message)
            print(bar())

            # Periodic summarization of working memory via the model (optional)
            cycle_no += 1
            if args.summarize_every and cycle_no % max(1, args.summarize_every) == 0 and mem.working:
                try:
                    summarize_working_memory(client, model=args.model, mem=mem, support=support)
                    mem.save()
                except Exception:
                    pass

        # Adaptive idle wait; increase when idle, decrease on interaction
        sleep_end = time.time() + max(0.1, adaptive_tick)
        while (
            time.time() < sleep_end
            and not stop_event.is_set()
            and datetime.now() < end
        ):
            time.sleep(0.1)
            try:
                line = user_input_queue.get_nowait()
                if line:
                    # Handle commands immediately; for normal text, push back and break
                    if line.startswith("/"):
                        cmd = line[1:].strip().lower()
                        if cmd in ("stop", "quit", "exit"):
                            print("[system] Stop requested.")
                            stop_event.set()
                            break
                        elif cmd.startswith("status"):
                            print(f"{S.BOLD}[status]{S.RESET} Goal: {args.goal or '(none)'}")
                            print(f"{S.BOLD}[status]{S.RESET} Time remaining: {time_left_str}")
                            wm = list(mem.working)[:8]
                            print(f"{S.BOLD}[status]{S.RESET} Working memory (up to 8):")
                            for i, w in enumerate(wm, 1):
                                bullet = f"{S.GRAY}{i}.{S.RESET}" if USE_COLOR else f"{i}."
                                print(f"  {bullet} {w}")
                            if mem.summary:
                                print(f"{S.BOLD}[status]{S.RESET} Summary: {mem.summary}")
                            print(f"{S.BOLD}[status]{S.RESET} Recent (last 5):")
                            for t, th, msg in interactions[-5:]:
                                print(f"  - {t} | THOUGHTS: {th} | MESSAGE: {msg}")
                        elif cmd.startswith("goal "):
                            args.goal = line.split(" ", 1)[1].strip()
                            mem.add_note(f"Goal: {args.goal}")
                            mem.add_working(f"Focus on goal: {args.goal}")
                            mem.save()
                            print("[system] Goal updated.")
                        elif cmd.startswith("note "):
                            note = line.split(" ", 1)[1].strip()
                            mem.add_note(note)
                            mem.save()
                            print("[system] Note added.")
                        elif cmd.startswith("forget"):
                            try:
                                parts = line.split()
                                n = int(parts[1]) if len(parts) > 1 else 1
                            except Exception:
                                n = 1
                            removed = mem.forget(max(1, n))
                            mem.save()
                            print(f"[system] Forgot {removed} item(s) from working memory.")
                        elif cmd.startswith("tick "):
                            try:
                                adaptive_tick = max(0.2, float(line.split(" ", 1)[1]))
                                print(f"[system] Tick updated to {adaptive_tick:.2f}s")
                            except Exception:
                                print("[system] Usage: /tick <seconds>")
                        elif cmd.startswith("extend "):
                            try:
                                extra_min = float(line.split(" ", 1)[1])
                                end = end + timedelta(minutes=extra_min)
                                print(f"[system] Extended by {extra_min} minutes.")
                            except Exception:
                                print("[system] Usage: /extend <minutes>")
                        elif cmd.startswith("export"):
                            try:
                                parts = line.split(maxsplit=1)
                                out_path = parts[1] if len(parts) > 1 else ".memory/export.json"
                                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                                with open(out_path, "w", encoding="utf-8") as f:
                                    json.dump(
                                        {
                                            "generated_at": datetime.now().isoformat(timespec="seconds"),
                                            "goal": args.goal,
                                            "memory": mem.to_dict(),
                                            "interactions": interactions,
                                        },
                                        f,
                                        ensure_ascii=False,
                                        indent=2,
                                    )
                                print(f"[system] Exported session to {out_path}")
                            except Exception as e:
                                print(f"[error] Export failed: {e}")
                        elif cmd in ("help", "?"):
                            print("Commands:")
                            print("  /stop | /quit | /exit   Stop the session")
                            print("  /status                  Show goal, memory, recent interactions")
                            print("  /goal <text>             Set or update the session goal")
                            print("  /note <text>             Add a persistent note")
                            print("  /forget [n]              Forget n recent working items (default 1)")
                            print("  /tick <seconds>          Adjust tick duration adaptively")
                            print("  /extend <minutes>        Extend session end time")
                            print("  /export [path]           Export session JSON (default .memory/export.json)")
                        else:
                            print(f"[system] Unknown command: /{cmd}")
                    else:
                        # normal text: put it back and break early to process next cycle
                        user_input_queue.put(line)
                        # On interaction, speed up temporarily
                        adaptive_tick = max(0.3, adaptive_tick * 0.75)
                        break
            except queue.Empty:
                pass

        # When idle, back off a bit to reduce cost
        if not stop_event.is_set() and datetime.now() < end:
            if user_input_queue.empty():
                idle_cycles += 1
                if idle_cycles % 3 == 0:
                    adaptive_tick = min(20.0, adaptive_tick * 1.25)
            else:
                idle_cycles = 0

    print("Shutting down. Thanks for running the experiment.")
    print(f"Total interactions: {len(interactions)}")
    if prev_id:
        print(f"Last response id: {prev_id}")


if __name__ == "__main__":
    main()

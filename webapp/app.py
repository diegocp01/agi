import os
import sys
import json
import time
import queue
import threading
import uuid
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from flask import Flask, render_template, request, jsonify, Response, stream_with_context

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# Reuse helpers from the CLI agent. `python webapp/app.py` only puts webapp/ on the
# import path, so add the repo root or the import fails.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alive_agent import (
    MemoryManager,
    ModelSupport,
    build_context,
    extract_output_text,
    format_time_left,
    request_tick,
    summarize_working_memory,
)


app = Flask(__name__)

# Stop a session whose ticks keep failing instead of spending API calls until it times out.
MAX_FAILED_TICKS = 3
# Upper bound on a session's remaining lifetime, for /start and /extend.
MAX_MINUTES = 60


class Session:
    def __init__(self, *, minutes: float, tick: float, model: str, goal: str):
        self.id = uuid.uuid4().hex[:10]
        self.start = datetime.now()
        self.end = self.start + timedelta(minutes=minutes)
        self.tick = max(0.5, tick)
        self.model = model
        self.goal = goal or ""
        self.prev_id: Optional[str] = None
        self.interactions: List[Tuple[str, str, str]] = []  # (time, thoughts, message)
        self.input_q: "queue.Queue[str]" = queue.Queue()
        self.sse_q: "queue.Queue[dict]" = queue.Queue()
        self.stop_event = threading.Event()
        self.mem = MemoryManager(path=f".memory/web_{self.id}.json")
        self.mem.save(self.mem.path)  # ensure dir exists
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.client = None

    def run(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            self.sse_q.put({"type": "error", "message": "OPENAI_API_KEY is not set"})
            return
        if OpenAI is None:
            self.sse_q.put({"type": "error", "message": "openai package not installed"})
            return
        self.client = OpenAI(api_key=api_key)

        adaptive_tick = self.tick
        cycle_no = 0
        self.mem.add_note(f"Goal: {self.goal}") if self.goal else None
        self.mem.add_working(f"Focus on goal: {self.goal}") if self.goal else None

        logging.info(f"Starting session {self.id} with model {self.model}")
        self.sse_q.put({
            "type": "status",
            "event": "started",
            "session": self.id,
            "start": self.start.strftime('%H:%M:%S'),
            "end": self.end.strftime('%H:%M:%S'),
            "model": self.model,
        })

        support = ModelSupport()
        failures = 0

        while not self.stop_event.is_set() and datetime.now() < self.end:
            # Drain inputs
            user_msgs: List[str] = []
            drained = True
            while drained and not self.stop_event.is_set():
                try:
                    line = self.input_q.get_nowait()
                except queue.Empty:
                    drained = False
                    break
                if not line:
                    continue
                if line.startswith("/"):
                    cmd = line[1:].strip().lower()
                    if cmd in ("stop", "quit", "exit"):
                        self.sse_q.put({"type": "status", "event": "stop_requested"})
                        self.stop_event.set()
                        break
                    elif cmd.startswith("goal "):
                        self.goal = line.split(" ", 1)[1].strip()
                        self.mem.add_note(f"Goal: {self.goal}")
                        self.mem.add_working(f"Focus on goal: {self.goal}")
                        self.mem.save()
                        self.sse_q.put({"type": "status", "event": "goal", "value": self.goal})
                    elif cmd.startswith("note "):
                        note = line.split(" ", 1)[1].strip()
                        self.mem.add_note(note)
                        self.mem.save()
                        self.sse_q.put({"type": "status", "event": "note"})
                    elif cmd.startswith("forget"):
                        try:
                            parts = line.split()
                            n = int(parts[1]) if len(parts) > 1 else 1
                        except Exception:
                            n = 1
                        removed = self.mem.forget(max(1, n))
                        self.mem.save()
                        self.sse_q.put({"type": "status", "event": "forget", "removed": removed})
                    elif cmd.startswith("tick "):
                        try:
                            adaptive_tick = max(0.2, float(line.split(" ", 1)[1]))
                            self.sse_q.put({"type": "status", "event": "tick", "value": adaptive_tick})
                        except Exception:
                            self.sse_q.put({"type": "error", "message": "Usage: /tick <seconds>"})
                    elif cmd.startswith("extend "):
                        try:
                            extra_min = float(line.split(" ", 1)[1])
                            new_end = self.end + timedelta(minutes=extra_min)
                        except Exception:
                            self.sse_q.put({"type": "error", "message": "Usage: /extend <minutes>"})
                            continue
                        if new_end - datetime.now() > timedelta(minutes=MAX_MINUTES):
                            self.sse_q.put({"type": "error", "message": f"Can't extend past {MAX_MINUTES} minutes from now."})
                            continue
                        self.end = new_end
                        self.sse_q.put({"type": "status", "event": "extend", "minutes": extra_min, "end": self.end.isoformat(timespec='seconds')})
                    else:
                        self.sse_q.put({"type": "error", "message": f"Unknown command: /{cmd}"})
                else:
                    user_msgs.append(line)

            if self.stop_event.is_set():
                break

            input_text = build_context(
                place="browser session",
                born_at=self.start,
                end=self.end,
                cycle=cycle_no + 1,
                first_cycle=self.prev_id is None and cycle_no == 0,
                goal=self.goal,
                mem=self.mem,
                interactions=self.interactions,
                human_msgs=user_msgs,
            )
            result = request_tick(
                self.client,
                model=self.model,
                place="browser session",
                end=self.end,
                input_text=input_text,
                prev_id=self.prev_id,
                support=support,
                should_stop=self.stop_event.is_set,
            )
            if result.error:
                failures += 1
                logging.warning(f"Session {self.id}: {result.error}")
                self.sse_q.put({"type": "error", "message": result.error})
                if result.fatal or failures >= MAX_FAILED_TICKS:
                    if not result.fatal:
                        self.sse_q.put({"type": "error", "message": f"Stopping after {failures} failed ticks in a row."})
                    self.stop_event.set()
                    break
            else:
                failures = 0
                self.prev_id = result.response_id
                thoughts, message = result.thoughts, result.message
                timestamp = datetime.now().strftime("%H:%M:%S")
                self.interactions.append((timestamp, thoughts, message))
                if message:
                    self.mem.add_working(message)
                cycle_no += 1

                self.sse_q.put({
                    "type": "interaction",
                    "time": timestamp,
                    "thoughts": thoughts,
                    "message": message,
                    "cycle": cycle_no,
                    "time_remaining": format_time_left(self.end),
                })

                # Periodic summary
                if cycle_no % 6 == 0 and self.mem.working:
                    try:
                        summarize_working_memory(self.client, model=self.model, mem=self.mem, support=support)
                        self.mem.save()
                        self.sse_q.put({"type": "status", "event": "summary", "text": self.mem.summary})
                    except Exception as e:
                        logging.warning(f"Summary generation failed: {e}")

            # sleep with early break on input
            sleep_end = time.time() + max(0.1, adaptive_tick)
            while time.time() < sleep_end and not self.stop_event.is_set() and datetime.now() < self.end:
                time.sleep(0.1)
                try:
                    line = self.input_q.get_nowait()
                    if line:
                        # Push back and break to next cycle
                        self.input_q.put(line)
                        break
                except queue.Empty:
                    pass

        logging.info(f"Session {self.id} stopped after {len(self.interactions)} interactions")
        self.sse_q.put({"type": "status", "event": "stopped", "total": len(self.interactions)})


SESSIONS: Dict[str, Session] = {}


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/start")
def start_session():
    data = request.get_json(force=True) if request.is_json else request.form
    try:
        minutes = float(data.get("minutes", 5))
        tick = float(data.get("tick", 5))
    except (TypeError, ValueError):
        return jsonify({"error": "minutes and tick must be numbers"}), 400
    if not 0 < minutes <= MAX_MINUTES:
        return jsonify({"error": f"minutes must be more than 0 and at most {MAX_MINUTES}"}), 400
    model = str(data.get("model", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))).strip()
    goal = str(data.get("goal", "")).strip()

    # Basic model validation to provide friendlier errors
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or OpenAI is None:
            raise RuntimeError("API not configured")
        tmp = OpenAI(api_key=api_key)
        
        # Try to validate the model by attempting a simple test call
        try:
            # First try the models.retrieve approach
            tmp.models.retrieve(model)
        except Exception:
            # If that fails, try a simple test call to see if the model works
            try:
                test_resp = tmp.responses.create(
                    model=model,
                    input="Test",
                    max_output_tokens=16,
                )
                # If we get here, the model is valid
            except Exception as test_e:
                return jsonify({"error": f"Model '{model}' not available or not supported for this account. Error: {test_e}"}), 400
                
    except Exception as e:
        return jsonify({"error": f"API configuration error: {e}"}), 400

    sess = Session(minutes=minutes, tick=tick, model=model, goal=goal)
    SESSIONS[sess.id] = sess
    sess.thread.start()
    return jsonify({"session_id": sess.id, "end": sess.end.isoformat(timespec='seconds')})


@app.get("/stream/<session_id>")
def stream(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        return jsonify({"error": "session not found"}), 404

    @stream_with_context
    def event_stream():
        # initial hello
        yield f"data: {json.dumps({'type':'hello','session':session_id})}\n\n"
        while True:
            try:
                evt = sess.sse_q.get(timeout=1.0)
            except queue.Empty:
                # heartbeat
                yield "event: ping\n\n"
                if sess.stop_event.is_set():
                    break
                continue
            try:
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
            except Exception:
                # if client disconnected, stop
                break
            if evt.get("type") == "status" and evt.get("event") == "stopped":
                break

    return Response(event_stream(), mimetype="text/event-stream")


@app.post("/input/<session_id>")
def send_input(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        return jsonify({"error": "session not found"}), 404
    data = request.get_json(force=True) if request.is_json else request.form
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"ok": False, "error": "empty"}), 400
    sess.input_q.put(text)
    return jsonify({"ok": True})


@app.post("/stop/<session_id>")
def stop_session(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        return jsonify({"error": "session not found"}), 404
    sess.stop_event.set()
    return jsonify({"ok": True})


@app.post("/test-model")
def test_model():
    """Test endpoint to debug model responses"""
    data = request.get_json(force=True) if request.is_json else request.form
    model = str(data.get("model", "gpt-4o-mini")).strip()
    test_prompt = "Respond with exactly two lines:\nTHOUGHTS: I am testing this model\nMESSAGE: This is a test message"
    
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or OpenAI is None:
            return jsonify({"error": "API not configured"}), 400
        
        client = OpenAI(api_key=api_key)
        
        # Test with responses API first, then fallback to chat completions
        try:
            resp = client.responses.create(
                model=model,
                input=test_prompt,
                max_output_tokens=200,
            )
            extracted_text = extract_output_text(resp)
            return jsonify({
                "success": True,
                "model": model,
                "api_type": "responses",
                "extracted_text": extracted_text,
                "response_type": str(type(resp)),
                "response_attrs": [attr for attr in dir(resp) if not attr.startswith('_')]
            })
        except Exception as e:
            # Try chat completions as fallback
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": test_prompt}],
                    max_tokens=200,
                )
                extracted_text = extract_output_text(resp)
                return jsonify({
                    "success": True,
                    "model": model,
                    "api_type": "chat_completions",
                    "extracted_text": extracted_text,
                    "response_type": str(type(resp)),
                    "response_attrs": [attr for attr in dir(resp) if not attr.startswith('_')]
                })
            except Exception as chat_e:
                return jsonify({
                    "success": False,
                    "model": model,
                    "responses_error": str(e),
                    "chat_error": str(chat_e),
                    "responses_error_type": str(type(e)),
                    "chat_error_type": str(type(chat_e))
                })
            
    except Exception as e:
        return jsonify({"error": f"Test failed: {e}"}), 500


if __name__ == "__main__":
    # Simple dev server. Local-only by default: there is no login, so anyone who can
    # reach it can spend your API key. Set HOST=0.0.0.0 to expose it on your network,
    # and FLASK_DEBUG=1 for the interactive debugger (never on an exposed server).
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5001")),
        debug=os.getenv("FLASK_DEBUG") == "1",
        threaded=True,
    )

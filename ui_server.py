"""Live UI for the RL tutor deep agent. Streams every step (plan, tool calls,
sub-agent work, file writes, results) to the browser over Server-Sent Events.

    uv run python ui_server.py          # real agent (needs ANTHROPIC_API_KEY)
    uv run python ui_server.py --demo   # scripted fake run, no API key needed
Then open http://localhost:8000
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DEMO = "--demo" in sys.argv
HERE = Path(__file__).parent


def _text_of(content):
    """Flatten message content (str or list of blocks) into (text, thinking)."""
    if isinstance(content, str):
        return content, ""
    text, think = [], []
    for b in content or []:
        if isinstance(b, dict):
            if b.get("type") == "text":
                text.append(b.get("text", ""))
            elif b.get("type") == "thinking":
                think.append(b.get("thinking", ""))
    return "\n".join(text), "\n".join(think)


def events_from_chunk(chunk):
    """Turn one LangGraph `updates` chunk (stream subgraphs=True) into UI events."""
    ns, data = chunk
    who = "main" if not ns else "sub-agent"
    for node, update in (data or {}).items():
        msgs = (update or {}).get("messages") if isinstance(update, dict) else None
        msgs = getattr(msgs, "value", msgs) or []
        if not isinstance(msgs, list):
            msgs = [msgs]
        for m in msgs:
            kind = getattr(m, "type", "")
            if kind == "ai":
                text, think = _text_of(m.content)
                if think:
                    yield {"kind": "thinking", "who": who, "text": think}
                if text.strip():
                    yield {"kind": "say", "who": who, "text": text}
                for tc in getattr(m, "tool_calls", []) or []:
                    yield {"kind": "tool_call", "who": who, "id": tc.get("id"), "name": tc["name"], "args": tc["args"]}
            elif kind == "tool":
                text, _ = _text_of(m.content)
                yield {"kind": "tool_result", "who": who, "id": getattr(m, "tool_call_id", None),
                       "name": getattr(m, "name", ""), "text": text[:3000]}


def demo_events(topic):
    steps = [
        {"kind": "say", "who": "main", "text": f"I'll plan a lesson on: {topic}."},
        {"kind": "tool_call", "who": "main", "name": "write_todos", "args": {"todos": [
            {"content": "Derive the result", "status": "in_progress"},
            {"content": "Verify numerically", "status": "pending"},
            {"content": "Assemble lesson.md", "status": "pending"}]}},
        {"kind": "tool_call", "who": "main", "id": "t1", "name": "task", "args": {"subagent_type": "derivation-agent", "description": "Derive the Bellman equation step by step"}},
        {"kind": "say", "who": "sub-agent", "text": "1. Define V(s)=E[sum gamma^t r_t | s0=s]. 2. Split off the first reward..."},
        {"kind": "tool_result", "who": "main", "id": "t1", "name": "task", "text": "V(s) = sum_a pi(a|s) sum_s' P(s'|s,a)[R + gamma V(s')]"},
        {"kind": "tool_call", "who": "main", "name": "write_file", "args": {"file_path": "/lesson/derivation.md", "content": "# Bellman derivation\n..."}},
        {"kind": "tool_call", "who": "main", "name": "task", "args": {"subagent_type": "simulation-agent", "description": "Check with 3-state MDP"}},
        {"kind": "tool_call", "who": "sub-agent", "name": "run_python", "args": {"code": "import numpy as np\n# value iteration..."}},
        {"kind": "tool_result", "who": "sub-agent", "name": "run_python", "text": "V = [1.83 2.41 3.0]  residual 1e-9"},
        {"kind": "tool_call", "who": "main", "name": "write_todos", "args": {"todos": [
            {"content": "Derive the result", "status": "completed"},
            {"content": "Verify numerically", "status": "completed"},
            {"content": "Assemble lesson.md", "status": "in_progress"}]}},
        {"kind": "tool_call", "who": "main", "name": "write_file", "args": {"file_path": "/lesson/lesson.md", "content": "# Lesson\nIntuition, derivation, simulation, exercises"}},
        {"kind": "say", "who": "main", "text": "Done. Lesson saved to /lesson/lesson.md."},
    ]
    for s in steps:
        time.sleep(0.9)
        yield s


def real_events(topic):
    from rl_tutor import agent
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": f"Teach me: {topic}"}]},
        stream_mode="updates", subgraphs=True,
    ):
        yield from events_from_chunk(chunk)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path.startswith("/docs/"):
            p = (HERE / "docs" / u.path[len("/docs/"):]).resolve()
            ok = str(p).startswith(str((HERE / "docs").resolve())) and p.is_file()
            body = p.read_bytes() if ok else b""
            self.send_response(200 if ok else 404)
            self.send_header("Content-Type", "image/jpeg" if p.suffix == ".jpg" else "application/octet-stream")
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/info":
            import os
            body = json.dumps({"mode": "demo" if DEMO else "live",
                               "model": "scripted demo" if DEMO else os.environ.get("TUTOR_MODEL", "anthropic:claude-sonnet-4-5")}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/run":
            topic = parse_qs(u.query).get("topic", ["the Bellman equation"])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for ev in (demo_events if DEMO else real_events)(topic):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: {\"kind\": \"done\"}\n\n")
            except Exception as e:
                self.wfile.write(f"data: {json.dumps({'kind': 'error', 'text': str(e)})}\n\n".encode())
            self.wfile.flush()
        elif u.path == "/file":
            p = (HERE / "workspace" / parse_qs(u.query).get("p", [""])[0].lstrip("/")).resolve()
            ok = str(p).startswith(str((HERE / "workspace").resolve())) and p.is_file()
            body = p.read_bytes() if ok else b"not found"
            self.send_response(200 if ok else 404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


if __name__ == "__main__":
    print(f"RL tutor UI ({'demo' if DEMO else 'live'} mode): http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()

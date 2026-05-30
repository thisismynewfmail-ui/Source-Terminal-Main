"""
End-to-end integration test for the OpenAI-compatible chat pipeline.

Spins up a tiny mock OpenAI server, points the app at it, drives /api/chat
through the Flask test client, and asserts:
  - the request carries the exact sampler wording + values,
  - the system prompt + memory land in ONE system message (memory below prompt),
  - the user turn is tagged name="User",
  - inline <think> reasoning is parsed into think/token stream events,
  - past <think> blocks are stripped from history on the next turn,
  - /api/health, /api/models, /api/test_connection, /api/config round-trip.

Memory (sentence-transformers) is stubbed so the test has no heavy deps.
Run:  python test_integration.py
"""

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import start

CAPTURED = []          # request bodies received by the mock server
SCRIPT = []            # list of {"content":...} or {"reasoning":...} deltas to stream


class MockOpenAI(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            body = json.dumps({"data": [{"id": "Omnibrain-UE"}, {"id": "Qwen3-8B"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        CAPTURED.append(json.loads(self.rfile.read(n) or b"{}"))
        # /completions (text) vs /chat/completions (delta) format.
        is_chat = self.path.rstrip("/").endswith("/chat/completions")
        lines = []
        for d in SCRIPT:
            if is_chat:
                delta = {}
                if "content" in d: delta["content"] = d["content"]
                if "reasoning" in d: delta["reasoning_content"] = d["reasoning"]
                lines.append("data: " + json.dumps({"choices": [{"delta": delta}]}))
            else:
                lines.append("data: " + json.dumps({"choices": [{"text": d.get("content", "")}]}))
        lines.append("data: " + json.dumps(
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "usage": {"completion_tokens": 5, "prompt_tokens": 21}}))
        lines.append("data: [DONE]")
        body = ("\n\n".join(lines) + "\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class StubLTM:
    """No-op long-term memory so the test needs no sentence-transformers."""
    def __init__(self):
        self.config = {"enable_injection": False, "enable_saving": False, "dumb_mode": False}
        self.last_action = "inject_off"
        self.last_interest = None
    def build_injection(self, q): return None, []
    def evaluate_and_store(self, u, a): pass


def sse_events(raw):
    out = []
    for line in raw.decode().split("\n"):
        if line.startswith("data: "):
            try: out.append(json.loads(line[6:]))
            except json.JSONDecodeError: pass
    return out


def main():
    srv = HTTPServer(("127.0.0.1", 0), MockOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"

    # Point the app at the mock + isolate chat storage in a temp dir.
    tmp = tempfile.mkdtemp()
    start.CHATS = tmp
    start.ACTIVE_ID_P = tmp + "/active_id.txt"
    start.get_ltm = lambda: StubLTM()
    start.CFG["base_url"] = base
    start.CFG["api_key"] = ""
    start.CFG["model"] = "Omnibrain-UE"
    start.CFG["username"] = "User"
    start.CFG["system_prompt"] = "You are Monika."
    start.CFG["is_thinking_model"] = True
    start.SETTINGS_P = tmp + "/settings.json"

    c = start.app.test_client()

    # ── /api/health + /api/models + /api/test_connection ──
    h = c.get("/api/health").get_json()
    assert h["connected"] is True, h
    ms = c.get("/api/models").get_json()
    names = [m["name"] for m in ms["models"]]
    assert "Omnibrain-UE" in names and "Qwen3-8B" in names, names
    tc = c.post("/api/test_connection", json={}).get_json()
    assert tc["ok"] is True and "Omnibrain-UE" in tc["models"]
    print("ok  health / models / test_connection")

    # ── /api/config round-trips connection + a sampler override ──
    c.post("/api/config", json={"system_prompt": "You are Monika.",
                                "params": {"temperature": 0.5}})
    cfg = c.get("/api/config").get_json()
    assert cfg["base_url"] == base
    assert cfg["params"]["temperature"] == 0.5
    assert cfg["sources"]["temperature"] == "user"
    # Reset the override so the chat test sees the requested default preset.
    c.post("/api/reset_all_params", json={})
    print("ok  config round-trip")

    # ── First chat turn: inline <think> reasoning ──
    SCRIPT[:] = [{"content": "<think>"}, {"content": "plan the reply"},
                 {"content": "</think>"}, {"content": "Hello "}, {"content": "User."}]
    CAPTURED.clear()
    raw = c.post("/api/chat", json={"message": "hi there"}).get_data()
    evs = sse_events(raw)
    kinds = [next(iter(e)) for e in evs]
    assert "think_start" in kinds and "think_end" in kinds, kinds
    tokens = "".join(e["token"] for e in evs if "token" in e)
    thinking = "".join(e["thinking"] for e in evs if "thinking" in e)
    assert tokens == "Hello User.", repr(tokens)
    assert thinking == "plan the reply", repr(thinking)
    assert any("done" in e for e in evs)
    print("ok  chat turn 1 (inline think parsed; content clean)")

    # ── Inspect the captured request body ──
    body = CAPTURED[-1]
    assert body["model"] == "Omnibrain-UE"
    # Exact sampler wording + values (the user's preset).
    for k, v in {"temperature": 1.15, "dynatemp_low": 0.85, "dynatemp_high": 1.3,
                 "dynatemp_exponent": 1.01, "top_p": 0.75, "top_k": 10, "min_p": 0.05,
                 "xtc_probability": 0.3, "dry_multiplier": 0.9, "frequency_penalty": 0.05,
                 "repetition_penalty_range": 1152, "dynamic_temperature": True,
                 "temperature_last": False}.items():
        assert body.get(k) == v, f"{k} expected {v}, got {body.get(k)!r}"
    assert body["dry_sequence_breakers"] == '"\\n", ":", "\\"", "*"', body.get("dry_sequence_breakers")
    assert "seed" not in body          # default -1 omitted
    # System message: single system turn, prompt present.
    assert body["messages"][0]["role"] == "system"
    assert "You are Monika." in body["messages"][0]["content"]
    # User turn tagged with the username.
    user_turns = [m for m in body["messages"] if m["role"] == "user"]
    assert user_turns[-1]["name"] == "User", user_turns[-1]
    assert user_turns[-1]["content"] == "hi there"
    # Thinking model → enable_thinking forwarded.
    assert body.get("chat_template_kwargs", {}).get("enable_thinking") is True
    print("ok  request body: exact samplers + system msg + name=User + enable_thinking")

    # ── Second turn: prior <think> must NOT re-enter history ──
    SCRIPT[:] = [{"content": "Second reply."}]
    CAPTURED.clear()
    c.post("/api/chat", json={"message": "again"}).get_data()
    body2 = CAPTURED[-1]
    joined = json.dumps(body2["messages"])
    assert "<think>" not in joined and "plan the reply" not in joined, joined
    # History now has: system, user(hi there), assistant(Hello User.), user(again)
    roles = [m["role"] for m in body2["messages"]]
    assert roles == ["system", "user", "assistant", "user"], roles
    assert body2["messages"][2]["content"] == "Hello User."
    print("ok  chat turn 2 (past reasoning stripped from history)")

    # ── reasoning_content field path ──
    SCRIPT[:] = [{"reasoning": "field-based reasoning"}, {"content": "Answer."}]
    CAPTURED.clear()
    raw3 = c.post("/api/chat", json={"message": "q"}).get_data()
    evs3 = sse_events(raw3)
    assert any("think_start" in e for e in evs3) and any("think_end" in e for e in evs3)
    th3 = "".join(e["thinking"] for e in evs3 if "thinking" in e)
    tk3 = "".join(e["token"] for e in evs3 if "token" in e)
    assert th3 == "field-based reasoning" and tk3 == "Answer.", (th3, tk3)
    print("ok  reasoning_content field handled")

    # ── Memory injection lands BELOW the system prompt, inside ONE system turn ──
    class InjLTM(StubLTM):
        def __init__(self):
            super().__init__()
            self.config = {"enable_injection": True, "enable_saving": False, "dumb_mode": False}
        def build_injection(self, q):
            return "[SYSTEM MEMORY CONTEXT]\nUser likes piano.", [{"id": 1}]
    start.get_ltm = lambda: InjLTM()
    SCRIPT[:] = [{"content": "Noted."}]
    CAPTURED.clear()
    c.post("/api/chat", json={"message": "remember?"}).get_data()
    sysmsgs = [m for m in CAPTURED[-1]["messages"] if m["role"] == "system"]
    assert len(sysmsgs) == 1, f"memory must not create a 2nd system turn: {len(sysmsgs)}"
    sc = sysmsgs[0]["content"]
    assert sc.index("You are Monika.") < sc.index("[SYSTEM MEMORY CONTEXT]"), sc
    assert "User likes piano." in sc
    print("ok  memory injected inside the single system block, below the prompt")

    # ── Local Jinja rendering → /v1/completions with a `prompt` ──
    start.get_ltm = lambda: StubLTM()
    start.CFG["render_template_locally"] = True
    start.CFG["chat_template"] = ""   # use engine default ChatML
    SCRIPT[:] = [{"content": "Rendered reply."}]
    CAPTURED.clear()
    raw4 = c.post("/api/chat", json={"message": "render please"}).get_data()
    body4 = CAPTURED[-1]
    assert "prompt" in body4 and "messages" not in body4, list(body4.keys())
    assert "<|im_start|>system\nYou are Monika." in body4["prompt"], body4["prompt"][:200]
    assert body4["prompt"].rstrip().endswith("<|im_start|>assistant"), body4["prompt"][-60:]
    assert "render please" in body4["prompt"]
    tk4 = "".join(e["token"] for e in sse_events(raw4) if "token" in e)
    assert tk4 == "Rendered reply.", tk4
    start.CFG["render_template_locally"] = False
    print("ok  local Jinja template → /completions prompt rendered")

    srv.shutdown()
    print("\nAll integration checks passed.")


if __name__ == "__main__":
    main()

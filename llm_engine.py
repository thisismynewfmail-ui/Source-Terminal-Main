"""
AutoType — OpenAI-compatible LLM engine

This module replaces the old Ollama integration. It talks to any
OpenAI-compatible endpoint (text-generation-webui / "oobabooga", llama.cpp
server, vLLM, KoboldCpp, TabbyAPI, LM Studio, the real OpenAI API, ...).

It is deliberately framework-free (only `requests`, plus `jinja2` which ships
with Flask) so the pure logic — context cropping, sampler assembly, think-tag
parsing, chat-template rendering — can be unit tested without a server.

Why raw `requests` instead of the `openai` package?
  The `openai` client validates request bodies and silently drops / rejects
  non-standard sampler fields (dynatemp_*, xtc_*, dry_*, repetition_penalty_*,
  ...). Those fields are the whole point here, so we POST the JSON ourselves
  and the extra samplers are PASSED THROUGH VERBATIM with the exact wording the
  backend expects.
"""

import re
import json
import requests

# ══════════════════════════════════════════════════════════════════
# Default connection / behaviour configuration
# ══════════════════════════════════════════════════════════════════
DEFAULT_CFG = {
    "base_url": "http://10.0.0.113:5000/v1",  # OpenAI-compatible base (…/v1)
    "api_key": "",                             # blank by default
    "model": "Omnibrain-UE",                   # default model name
    "username": "User",                        # how the human is named to the model
    "system_prompt": "",                       # set + saved in the settings menu
    "context_size": 8196,                      # context window budget (tokens)
    "crop_threshold": 0.95,                    # crop history at this fullness (0-1)
    "chat_template": "",                        # optional Jinja2 override (blank = server-side)
    "render_template_locally": False,           # apply chat_template here + use /completions
    "think_enabled": True,                      # request reasoning from thinking models
    "think_visible": False,                     # show the <think> block in the UI
    "show_stats": False,                        # show generation info under each message
    "is_thinking_model": False,                 # auto-detected, user-overridable
}

# ══════════════════════════════════════════════════════════════════
# Sampler / generation parameter definitions
#
# Every key here is sent to the endpoint AT THE TOP LEVEL of the request
# body using EXACTLY this name. The defaults match the user's requested
# preset so they are passed correctly out of the box.
# ══════════════════════════════════════════════════════════════════
PARAM_DEFS = {
    # ── Core sampling ──────────────────────────────────────────────
    "temperature":           {"type": "float", "default": 1.15, "min": 0.0,  "max": 5.0,   "step": 0.01, "cat": "sampling", "desc": "Randomness"},
    "top_p":                 {"type": "float", "default": 0.75, "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "sampling", "desc": "Nucleus (top-p)"},
    "top_k":                 {"type": "int",   "default": 10,   "min": 0,    "max": 200,   "step": 1,    "cat": "sampling", "desc": "Top-k pool"},
    "min_p":                 {"type": "float", "default": 0.05, "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "sampling", "desc": "Min-p"},
    "typical_p":             {"type": "float", "default": 1.0,  "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "sampling", "desc": "Typical-p"},
    "top_a":                 {"type": "float", "default": 0.0,  "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "sampling", "desc": "Top-a"},
    "tfs":                   {"type": "float", "default": 1.0,  "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "sampling", "desc": "Tail-free sampling"},
    "smoothing_factor":      {"type": "float", "default": 0.0,  "min": 0.0,  "max": 10.0,  "step": 0.01, "cat": "sampling", "desc": "Quadratic smoothing"},
    # ── Dynamic temperature ────────────────────────────────────────
    "dynamic_temperature":   {"type": "bool",  "default": True,                                          "cat": "dynatemp",  "desc": "Enable dynamic temperature"},
    "dynatemp_low":          {"type": "float", "default": 0.85, "min": 0.0,  "max": 5.0,   "step": 0.01, "cat": "dynatemp",  "desc": "DynaTemp low"},
    "dynatemp_high":         {"type": "float", "default": 1.3,  "min": 0.0,  "max": 5.0,   "step": 0.01, "cat": "dynatemp",  "desc": "DynaTemp high"},
    "dynatemp_exponent":     {"type": "float", "default": 1.01, "min": 0.0,  "max": 5.0,   "step": 0.01, "cat": "dynatemp",  "desc": "DynaTemp exponent"},
    "temperature_last":      {"type": "bool",  "default": False,                                         "cat": "dynatemp",  "desc": "Apply temperature last"},
    # ── XTC (Exclude Top Choices) ──────────────────────────────────
    "xtc_probability":       {"type": "float", "default": 0.3,  "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "xtc",       "desc": "XTC probability"},
    "xtc_threshold":         {"type": "float", "default": 0.1,  "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "xtc",       "desc": "XTC threshold"},
    # ── DRY (Don't Repeat Yourself) ────────────────────────────────
    "dry_multiplier":        {"type": "float", "default": 0.9,  "min": 0.0,  "max": 5.0,   "step": 0.01, "cat": "dry",       "desc": "DRY multiplier"},
    "dry_base":              {"type": "float", "default": 1.75, "min": 0.0,  "max": 5.0,   "step": 0.01, "cat": "dry",       "desc": "DRY base"},
    "dry_allowed_length":    {"type": "int",   "default": 2,    "min": 1,    "max": 64,    "step": 1,    "cat": "dry",       "desc": "DRY allowed length"},
    "dry_sequence_breakers": {"type": "str",   "default": '"\\n", ":", "\\"", "*"',                      "cat": "dry",       "desc": "DRY sequence breakers"},
    # ── Penalties ──────────────────────────────────────────────────
    "frequency_penalty":         {"type": "float", "default": 0.05, "min": -2.0, "max": 2.0,   "step": 0.01, "cat": "penalties", "desc": "Frequency penalty"},
    "presence_penalty":          {"type": "float", "default": 0.0,  "min": -2.0, "max": 2.0,   "step": 0.01, "cat": "penalties", "desc": "Presence penalty"},
    "repetition_penalty":        {"type": "float", "default": 1.0,  "min": 1.0,  "max": 2.0,   "step": 0.01, "cat": "penalties", "desc": "Repetition penalty"},
    "repetition_penalty_range":  {"type": "int",   "default": 1152, "min": 0,    "max": 32768, "step": 1,    "cat": "penalties", "desc": "Repetition penalty range"},
    # ── Mirostat ───────────────────────────────────────────────────
    "mirostat_mode":         {"type": "int",   "default": 0,    "min": 0,    "max": 2,     "step": 1,    "cat": "mirostat",  "desc": "Mirostat mode (0=off)"},
    "mirostat_tau":          {"type": "float", "default": 5.0,  "min": 0.0,  "max": 10.0,  "step": 0.1,  "cat": "mirostat",  "desc": "Mirostat tau"},
    "mirostat_eta":          {"type": "float", "default": 0.1,  "min": 0.0,  "max": 1.0,   "step": 0.01, "cat": "mirostat",  "desc": "Mirostat eta"},
    # ── Generation ─────────────────────────────────────────────────
    "max_tokens":            {"type": "int",   "default": 512,  "min": 1,    "max": 32768, "step": 1,    "cat": "generation", "desc": "Max new tokens"},
    "seed":                  {"type": "int",   "default": -1,   "min": -1,   "max": 2**31 - 1, "step": 1, "cat": "generation", "desc": "Seed (-1 = random)"},
    "stop":                  {"type": "list",  "default": [],                                            "cat": "generation", "desc": "Stop sequences"},
}

# Order of category groups as rendered in the UI.
PARAM_CATEGORIES = ["sampling", "dynatemp", "xtc", "dry", "penalties", "mirostat", "generation"]

# Model-name fragments that hint a reasoning / "thinking" model. Detection is
# only a hint — inline <think> tags (or a reasoning_content field) seen during
# streaming are always handled regardless of the model name.
THINKING_PATTERNS = [
    "qwen3", "deepseek-r1", "deepseek-v3.1", "qwq", "gpt-oss",
    "magistral", "reason", "-r1", "think", "o1", "o3", "marco-o1",
]

# A sane ChatML default used only when local rendering is enabled but the
# user has not supplied their own chat_template.
DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


# ══════════════════════════════════════════════════════════════════
# Escaping helpers (stop sequences round-trip through the UI)
# ══════════════════════════════════════════════════════════════════
def unescape(s):
    """\\n → newline, \\t → tab, etc. (used for stop tokens typed in the UI)."""
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r").replace("\\\\", "\\")


def reescape(s):
    """Inverse of unescape — for displaying stop tokens safely in the UI."""
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def coerce_param(key, value):
    """Coerce a raw value to the declared type for `key`. Returns None on failure."""
    p = PARAM_DEFS.get(key)
    if not p:
        return None
    t = p["type"]
    try:
        if t == "int":
            return int(value)
        if t == "float":
            return float(value)
        if t == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("true", "1", "yes", "on")
            return bool(value)
        if t == "str":
            return str(value)
        if t == "list":
            if isinstance(value, list):
                return [str(x) for x in value]
            if isinstance(value, str):
                return [unescape(x.strip()) for x in value.split(",") if x.strip()]
            return []
    except (ValueError, TypeError):
        return None
    return None


# ══════════════════════════════════════════════════════════════════
# Sampler assembly — every value goes top-level with the exact name
# ══════════════════════════════════════════════════════════════════
def build_sampler_params(values):
    """
    Build the dict of sampler/generation parameters to merge into the request
    body at the TOP LEVEL. `values` maps every PARAM_DEFS key to its effective
    value. All known samplers are sent so a configured preset is applied in
    full; servers ignore names they do not implement.
    """
    out = {}
    for key, p in PARAM_DEFS.items():
        v = values.get(key, p["default"])
        if key == "stop":
            if v:
                out["stop"] = v
            continue
        if key == "seed":
            # -1 means "random" → omit so the server picks a fresh seed.
            if isinstance(v, int) and v >= 0:
                out["seed"] = v
            continue
        if key == "max_tokens":
            if v and v > 0:
                out["max_tokens"] = v
            continue
        if key == "dry_sequence_breakers":
            if v not in (None, ""):
                out["dry_sequence_breakers"] = v
            continue
        out[key] = v
    return out


# ══════════════════════════════════════════════════════════════════
# Context-window cropping
# ══════════════════════════════════════════════════════════════════
def est_tokens(text):
    """Rough token estimate (~4 chars/token). No tokenizer dependency."""
    if not text:
        return 0
    return len(text) // 4 + 1


def crop_history_to_context(history, context_size, crop_threshold,
                            sys_tokens=0, response_reserve=0):
    """
    Drop the OLDEST conversation messages so the prompt fits the context window.

    The system block (measured as `sys_tokens`) is reserved and never counted as
    droppable — system messages are passed separately and always kept. Cropping
    only ever removes WHOLE messages, never partial text, producing a clean
    cutoff that lets a conversation continue indefinitely.

    Cropping starts once fullness would exceed `crop_threshold` of the window
    (e.g. 0.80 → start culling at 80% full). The newest messages are kept; the
    oldest fall out first. At least the most recent message is always retained,
    so the chat is never emptied.

    Returns (kept_messages, dropped_count, used_tokens).
    """
    threshold = max(0.05, min(1.0, crop_threshold))
    cap = int(context_size * threshold) - max(0, response_reserve)
    if cap < 1:
        cap = max(1, context_size // 2)

    budget = cap - max(0, sys_tokens)
    if budget < 1:
        # System block alone is huge — still keep the newest message so the
        # conversation is never wiped entirely.
        budget = 1

    kept = []
    total = 0
    for msg in reversed(history):              # newest → oldest
        cost = est_tokens(msg.get("content", "")) + 4   # +4 role/format overhead
        if kept and (total + cost) > budget:
            break                               # older messages fall out of context
        kept.append(msg)
        total += cost
    kept.reverse()
    return kept, (len(history) - len(kept)), total


# ══════════════════════════════════════════════════════════════════
# Thinking / reasoning handling
# ══════════════════════════════════════════════════════════════════
def detect_thinking_model(name):
    """Heuristic: does the model name look like a reasoning model?"""
    if not name:
        return False
    nl = name.lower()
    return any(p in nl for p in THINKING_PATTERNS)


def strip_think(text):
    """
    Remove <think>…</think> blocks (including an unterminated trailing one).
    Used so PAST reasoning never re-enters the prompt / chat history.
    """
    if not text:
        return text or ""
    text = re.sub(r'<think>[\s\S]*?</think>\s*', '', text)
    text = re.sub(r'<think>[\s\S]*$', '', text)
    return text.strip()


def split_think(text):
    """Split a finished message into (thinking, content)."""
    if not text:
        return "", text or ""
    m = re.search(r'<think>([\s\S]*?)</think>', text)
    if m:
        thinking = m.group(1).strip()
        content = (text[:m.start()] + text[m.end():]).strip()
        return thinking, content
    i = text.find('<think>')
    if i != -1:                                 # unterminated
        return text[i + len('<think>'):].strip(), text[:i].strip()
    return "", text.strip()


class ThinkStreamParser:
    """
    Incremental parser that separates inline <think>…</think> reasoning from
    normal content in a token stream. Robust to tags split across chunks.

    feed(text) -> list of events, each one of:
        ("think_start",) ("think_end",) ("think", str) ("token", str)
    """
    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self):
        self.mode = "content"      # or "think"
        self.buf = ""
        self.full_think = ""
        self.full_content = ""

    @staticmethod
    def _safe_len(s, tag):
        """How much of `s` can be emitted without splitting a future `tag`."""
        maxk = min(len(tag) - 1, len(s))
        for k in range(maxk, 0, -1):
            if s.endswith(tag[:k]):
                return len(s) - k
        return len(s)

    def feed(self, text):
        if not text:
            return []
        self.buf += text
        events = []
        while self.buf:
            if self.mode == "content":
                idx = self.buf.find(self.OPEN)
                if idx == -1:
                    safe = self._safe_len(self.buf, self.OPEN)
                    if safe > 0:
                        chunk = self.buf[:safe]
                        self.full_content += chunk
                        events.append(("token", chunk))
                        self.buf = self.buf[safe:]
                    break
                if idx > 0:
                    chunk = self.buf[:idx]
                    self.full_content += chunk
                    events.append(("token", chunk))
                self.buf = self.buf[idx + len(self.OPEN):]
                self.mode = "think"
                events.append(("think_start",))
            else:  # think
                idx = self.buf.find(self.CLOSE)
                if idx == -1:
                    safe = self._safe_len(self.buf, self.CLOSE)
                    if safe > 0:
                        chunk = self.buf[:safe]
                        self.full_think += chunk
                        events.append(("think", chunk))
                        self.buf = self.buf[safe:]
                    break
                if idx > 0:
                    chunk = self.buf[:idx]
                    self.full_think += chunk
                    events.append(("think", chunk))
                self.buf = self.buf[idx + len(self.CLOSE):]
                self.mode = "content"
                events.append(("think_end",))
        return events

    def finish(self):
        """Flush any buffered text at end-of-stream."""
        events = []
        if self.buf:
            if self.mode == "content":
                self.full_content += self.buf
                events.append(("token", self.buf))
            else:
                self.full_think += self.buf
                events.append(("think", self.buf))
            self.buf = ""
        if self.mode == "think":
            self.mode = "content"
            events.append(("think_end",))
        return events


# ══════════════════════════════════════════════════════════════════
# Chat-template rendering (local Jinja, optional)
# ══════════════════════════════════════════════════════════════════
def _raise_exception(msg):
    raise ValueError(msg)


def render_chat_template(template_str, messages, add_generation_prompt=True,
                         bos_token="", eos_token=""):
    """
    Render a Hugging-Face-style Jinja chat template locally. Used only when
    `render_template_locally` is on, so the produced prompt can be sent to
    /v1/completions and the user gets exact control over the format (system
    message + injected memories land inside the system prompt tags).
    """
    from jinja2 import Environment
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    tmpl_src = template_str.strip() or DEFAULT_CHAT_TEMPLATE
    try:
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    except Exception:
        env = Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise_exception
    tmpl = env.from_string(tmpl_src)
    return tmpl.render(
        messages=messages,
        add_generation_prompt=add_generation_prompt,
        bos_token=bos_token,
        eos_token=eos_token,
    )


# ══════════════════════════════════════════════════════════════════
# Endpoint helpers
# ══════════════════════════════════════════════════════════════════
def _base(base_url):
    return (base_url or "").rstrip("/")


def headers(api_key):
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = "Bearer " + api_key
    return h


def list_models(base_url, api_key, timeout=6):
    """GET {base}/models → list of model id strings (raises on failure)."""
    r = requests.get(_base(base_url) + "/models", headers=headers(api_key), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    rows = data.get("data", data) if isinstance(data, dict) else data
    out = []
    for m in rows or []:
        if isinstance(m, dict):
            mid = m.get("id") or m.get("name")
        else:
            mid = str(m)
        if mid:
            out.append(mid)
    return out


def test_connection(base_url, api_key, timeout=6):
    """Probe the endpoint. Returns {ok, models, error}."""
    try:
        models = list_models(base_url, api_key, timeout=timeout)
        return {"ok": True, "models": models, "error": ""}
    except requests.exceptions.RequestException as e:
        return {"ok": False, "models": [], "error": str(e)}
    except Exception as e:  # noqa: BLE001 — surface any parsing error to the UI
        return {"ok": False, "models": [], "error": str(e)}


# ══════════════════════════════════════════════════════════════════
# Streaming chat — yields structured events
# ══════════════════════════════════════════════════════════════════
def _extract_stats(payload):
    """Pull token/timing stats out of a finished chunk (best effort)."""
    st = {}
    usage = payload.get("usage") or {}
    timings = payload.get("timings") or {}      # llama.cpp style
    if usage:
        if usage.get("completion_tokens") is not None:
            st["eval_count"] = usage.get("completion_tokens")
        if usage.get("prompt_tokens") is not None:
            st["prompt_eval_count"] = usage.get("prompt_tokens")
    if timings:
        if timings.get("predicted_n") is not None:
            st["eval_count"] = timings.get("predicted_n")
        if timings.get("prompt_n") is not None:
            st["prompt_eval_count"] = timings.get("prompt_n")
        if timings.get("predicted_ms"):
            st["eval_duration"] = int(timings["predicted_ms"] * 1e6)
        if timings.get("prompt_ms"):
            st["prompt_eval_duration"] = int(timings["prompt_ms"] * 1e6)
        if timings.get("predicted_ms") and timings.get("prompt_ms"):
            st["total_duration"] = int((timings["predicted_ms"] + timings["prompt_ms"]) * 1e6)
    return st


def stream_chat(cfg, sampler, api_messages, think_enabled=True, timeout=600):
    """
    Stream a completion from the OpenAI-compatible endpoint.

    Yields event dicts:
        {"type": "think_start"} / {"type": "think_end"}
        {"type": "thinking", "text": ...}
        {"type": "token", "text": ...}
        {"type": "error", "error": ...}
        {"type": "final", "content": ..., "thinking": ..., "stats": {...}}

    `cfg`     – connection/behaviour dict (see DEFAULT_CFG)
    `sampler` – output of build_sampler_params()
    `api_messages` – list of {"role","content"[, "name"]}, system already merged
    """
    base = _base(cfg.get("base_url", ""))
    model = cfg.get("model", "")
    api_key = cfg.get("api_key", "")
    is_thinking = cfg.get("is_thinking_model", False)
    use_local_template = cfg.get("render_template_locally") and (
        cfg.get("chat_template", "").strip() or True)

    payload = {"model": model, "stream": True}
    payload.update(sampler)

    # Thinking toggle: communicated the modern, widely-supported way. Servers
    # that don't understand it simply ignore the extra field.
    if is_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(think_enabled)}

    if use_local_template:
        prompt = render_chat_template(cfg.get("chat_template", ""), api_messages,
                                      add_generation_prompt=True)
        payload["prompt"] = prompt
        url = base + "/completions"
        chat_mode = False
    else:
        payload["messages"] = api_messages
        url = base + "/chat/completions"
        chat_mode = True

    parser = ThinkStreamParser()
    reasoning_open = False
    reasoning_text = ""
    stats = {}

    try:
        r = requests.post(url, json=payload, headers=headers(api_key),
                          stream=True, timeout=timeout)
    except requests.exceptions.RequestException as e:
        yield {"type": "error", "error": f"Cannot reach endpoint: {e}"}
        return

    if r.status_code != 200:
        try:
            body = r.json()
            err = body.get("error")
            msg = err.get("message") if isinstance(err, dict) else (err or r.text)
        except Exception:
            msg = r.text or f"HTTP {r.status_code}"
        yield {"type": "error", "error": f"Endpoint {r.status_code}: {msg}"}
        return

    try:
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                d = json.loads(chunk)
            except json.JSONDecodeError:
                continue

            choices = d.get("choices") or [{}]
            choice = choices[0] if choices else {}

            if chat_mode:
                delta = choice.get("delta") or {}
                rc = delta.get("reasoning_content")
                ct = delta.get("content")
            else:
                rc = None
                ct = choice.get("text")

            if rc:
                if not reasoning_open:
                    reasoning_open = True
                    yield {"type": "think_start"}
                reasoning_text += rc
                yield {"type": "thinking", "text": rc}

            if ct:
                if reasoning_open:
                    reasoning_open = False
                    yield {"type": "think_end"}
                for ev in parser.feed(ct):
                    if ev[0] == "token":
                        yield {"type": "token", "text": ev[1]}
                    elif ev[0] == "think":
                        yield {"type": "thinking", "text": ev[1]}
                    elif ev[0] == "think_start":
                        yield {"type": "think_start"}
                    elif ev[0] == "think_end":
                        yield {"type": "think_end"}

            new_stats = _extract_stats(d)
            if new_stats:
                stats.update(new_stats)
    except requests.exceptions.RequestException as e:
        yield {"type": "error", "error": f"Stream interrupted: {e}"}
        return

    for ev in parser.finish():
        if ev[0] == "token":
            yield {"type": "token", "text": ev[1]}
        elif ev[0] == "think":
            yield {"type": "thinking", "text": ev[1]}
        elif ev[0] == "think_end":
            yield {"type": "think_end"}
    if reasoning_open:
        yield {"type": "think_end"}

    full_think = (reasoning_text + parser.full_think).strip()
    full_content = parser.full_content.strip()
    yield {"type": "final", "content": full_content,
           "thinking": full_think, "stats": stats}

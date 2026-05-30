# AutoType v2.0 — OpenAI-compatible LLM chat terminal

A local, themeable chat UI that talks to **any OpenAI-compatible endpoint**
(text-generation-webui / "oobabooga", llama.cpp server, vLLM, KoboldCpp,
TabbyAPI, LM Studio, or the real OpenAI API). The old Ollama integration has
been removed.

## Run

```bash
python start.py
```

Opens on <http://localhost:7865> (and your LAN IP). Dependencies auto-install
on first run; or `pip install -r requirements.txt`.

## Connecting (System ▸ Connection)

| Setting       | Default                       | Notes |
|---------------|-------------------------------|-------|
| **Endpoint**  | `http://10.0.0.113:5000/v1`   | OpenAI base URL ending in `/v1`. |
| **API Key**   | *(blank)*                     | `Authorization: Bearer …` when set. |
| **Model**     | `Omnibrain-UE`                | Type it directly, or **SCAN** to list `/v1/models`. |
| **Username**  | `User`                        | The human's name; sent as `name` on each user turn and shown as **USER**. |

Use **TEST** for an explicit connection check; the dot by the model name is a
live connection indicator (polls `/v1/models`).

Settings persist to `data/settings.json` and survive restarts. Sampler presets
can also be saved/loaded from the **System** tab.

## Context handling (System ▸ Context)

- **Context Size** (default **8196**) — the token budget for the prompt.
- **Crop At %** (default **95%**) — once the conversation fills past this much
  of the window, the **oldest** messages drop out automatically, in the
  background, **whole messages only** (never mid-message).
- The **system prompt is never cropped**, and the newest messages are always
  kept, so conversations can continue indefinitely with a clean cutoff.
  Lower the % (e.g. 80) to start culling earlier.

## System prompt, chat template & memory

- Set the **system message** in System ▸ System Prompt (`<|DATE|>` expands to
  the current date/time). It is saved with your settings.
- By default the endpoint applies the **model's own Jinja chat template**
  server-side. Injected long-term memories are appended **below the system
  prompt inside the same system message**, so after templating they sit within
  the system-prompt tags — never as a stray second system turn.
- Power users can toggle **Render Locally** and paste a Jinja chat template to
  format the prompt here and POST to `/v1/completions` for exact control.

## Sampling (Sampling tab)

Every sampler is sent to the endpoint **with its exact name** at the top level
of the request, so backend-specific samplers pass through verbatim. Defaults
match this preset:

```
temperature: 1.15        dynatemp_low: 0.85       dynatemp_high: 1.3
dynatemp_exponent: 1.01  top_p: 0.75              top_k: 10
min_p: 0.05              xtc_probability: 0.3     dry_multiplier: 0.9
frequency_penalty: 0.05  repetition_penalty_range: 1152
dynamic_temperature: true  temperature_last: false
dry_sequence_breakers: '"\n", ":", "\"", "*"'
```

> Note: raw `requests` is used (not the `openai` SDK) precisely so these
> non-standard samplers are not stripped or rejected.

## Thinking models

- Auto-detected by name; use **Force Think UI** for custom names. When active,
  `chat_template_kwargs.enable_thinking` is forwarded.
- **Enable** toggles whether reasoning is requested.
- **Show Thinking** reveals the `<think>…</think>` block (collapsible). With it
  **off**, the reply looks like a normal message — but reasoning is still
  indicated live while generating.
- Past `<think>` blocks are stripped from history on every send, so old
  reasoning never re-enters the context (it's kept only for display).
- **Gen Info** (System ▸ Display, off by default) shows tok/s + token counts
  under each message. Both inline `<think>` tags and a `reasoning_content`
  field are supported.

## Files

- `start.py` — Flask app, routes, entry point.
- `llm_engine.py` — OpenAI-compatible engine: sampler assembly, context
  cropping, `<think>` stream parser, local Jinja rendering (framework-free).
- `memory.py` — optional long-term memory.
- `templates/index.html` — the UI.
- `test_llm_engine.py`, `test_integration.py` — tests (`python test_llm_engine.py`).

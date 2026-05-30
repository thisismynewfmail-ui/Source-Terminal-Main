"""
Unit tests for llm_engine — the OpenAI-compatible engine logic.

These cover the parts that are easy to get wrong and have no network/Flask
dependency: context cropping, sampler assembly (exact wording), the streaming
<think> parser, think stripping, and local chat-template rendering.

Run:  python test_llm_engine.py      (or:  python -m pytest test_llm_engine.py)
"""

import llm_engine as E


def _mk(n, role="user", chars=400):
    return [{"role": role, "content": ("x" * chars) + str(i)} for i in range(n)]


# ── Sampler assembly: exact names + values ─────────────────────────
def test_sampler_exact_wording():
    vals = {k: p["default"] for k, p in E.PARAM_DEFS.items()}
    s = E.build_sampler_params(vals)
    # The user's preset must be passed through verbatim.
    assert s["temperature"] == 1.15
    assert s["dynatemp_low"] == 0.85
    assert s["dynatemp_high"] == 1.3
    assert s["dynatemp_exponent"] == 1.01
    assert s["top_p"] == 0.75
    assert s["top_k"] == 10
    assert s["min_p"] == 0.05
    assert s["xtc_probability"] == 0.3
    assert s["dry_multiplier"] == 0.9
    assert s["frequency_penalty"] == 0.05
    assert s["repetition_penalty_range"] == 1152
    assert s["dynamic_temperature"] is True
    assert s["temperature_last"] is False
    assert s["dry_sequence_breakers"] == '"\\n", ":", "\\"", "*"'
    print("ok  test_sampler_exact_wording")


def test_sampler_omits_random_seed_and_empty_stop():
    vals = {k: p["default"] for k, p in E.PARAM_DEFS.items()}
    s = E.build_sampler_params(vals)
    assert "seed" not in s          # default -1 → omitted (random)
    assert "stop" not in s          # empty list → omitted
    vals["seed"] = 1234
    vals["stop"] = ["\nUser:"]
    s2 = E.build_sampler_params(vals)
    assert s2["seed"] == 1234
    assert s2["stop"] == ["\nUser:"]
    print("ok  test_sampler_omits_random_seed_and_empty_stop")


# ── Context cropping ───────────────────────────────────────────────
def test_crop_drops_oldest_keeps_newest():
    hist = _mk(80, chars=800)            # ~201 tok each → ~16k tok total
    kept, dropped, used = E.crop_history_to_context(
        hist, context_size=8196, crop_threshold=0.95, sys_tokens=0)
    assert dropped > 0                   # something fell out
    assert kept[-1] is hist[-1]          # newest always kept
    assert kept == hist[len(hist) - len(kept):]   # contiguous tail (clean cutoff)
    # Used budget respects threshold.
    assert used <= int(8196 * 0.95) + 110
    print(f"ok  test_crop_drops_oldest_keeps_newest (kept {len(kept)}/{len(hist)})")


def test_crop_threshold_smaller_drops_more():
    hist = _mk(80, chars=800)
    kept_hi, drop_hi, _ = E.crop_history_to_context(hist, 8196, 0.95, 0)
    kept_lo, drop_lo, _ = E.crop_history_to_context(hist, 8196, 0.50, 0)
    assert drop_lo > drop_hi             # lower threshold culls earlier/more
    print(f"ok  test_crop_threshold_smaller_drops_more (95%→{drop_hi}, 50%→{drop_lo})")


def test_crop_never_empties_chat():
    # One giant message bigger than the whole window.
    hist = [{"role": "user", "content": "y" * 100000}]
    kept, dropped, _ = E.crop_history_to_context(hist, 8196, 0.95, sys_tokens=0)
    assert len(kept) == 1                # never removes the last message
    assert dropped == 0
    # Even with a huge system block, the newest message survives.
    hist2 = _mk(10, chars=400)
    kept2, _, _ = E.crop_history_to_context(hist2, 8196, 0.95, sys_tokens=999999)
    assert len(kept2) >= 1
    print("ok  test_crop_never_empties_chat")


def test_crop_whole_messages_only():
    hist = _mk(80, chars=800)
    kept, _, _ = E.crop_history_to_context(hist, 8196, 0.80, 0)
    # Every kept item must be an unmodified original (no partial slicing).
    for m in kept:
        assert m in hist
    print("ok  test_crop_whole_messages_only")


# ── Think handling ─────────────────────────────────────────────────
def test_strip_and_split_think():
    txt = "<think>secret reasoning</think>Hello there."
    assert E.strip_think(txt) == "Hello there."
    think, content = E.split_think(txt)
    assert think == "secret reasoning"
    assert content == "Hello there."
    # Unterminated think block.
    assert E.strip_think("<think>still going") == ""
    print("ok  test_strip_and_split_think")


def test_think_stream_parser_split_across_chunks():
    p = E.ThinkStreamParser()
    events = []
    # Feed the tags broken across arbitrary chunk boundaries.
    for piece in ["Hel", "lo <th", "ink>rea", "soning</thi", "nk> world", "!"]:
        events += p.feed(piece)
    events += p.finish()
    kinds = [e[0] for e in events]
    assert "think_start" in kinds and "think_end" in kinds
    assert p.full_content == "Hello  world!"
    assert p.full_think == "reasoning"
    # Tokens before think_start must not leak any partial "<think>".
    pre = "".join(e[1] for e in events if e[0] == "token")
    assert "<think>" not in pre and "</think>" not in pre
    print("ok  test_think_stream_parser_split_across_chunks")


def test_think_stream_no_tags():
    p = E.ThinkStreamParser()
    out = []
    for piece in ["normal ", "answer ", "text"]:
        out += p.feed(piece)
    out += p.finish()
    assert p.full_content == "normal answer text"
    assert p.full_think == ""
    print("ok  test_think_stream_no_tags")


def test_detect_thinking_model():
    assert E.detect_thinking_model("Qwen3-8B")
    assert E.detect_thinking_model("DeepSeek-R1-Distill")
    assert not E.detect_thinking_model("Omnibrain-UE")
    print("ok  test_detect_thinking_model")


# ── Local chat-template rendering ──────────────────────────────────
def test_render_chat_template_system_and_memory_inside_tags():
    # Memory is appended to the system message → must land inside system tags.
    sys_block = "You are Monika.\n\n[SYSTEM MEMORY CONTEXT]\nremembered thing"
    messages = [
        {"role": "system", "content": sys_block},
        {"role": "user", "content": "hi"},
    ]
    out = E.render_chat_template("", messages, add_generation_prompt=True)
    assert "<|im_start|>system\n" + sys_block + "<|im_end|>" in out
    assert "[SYSTEM MEMORY CONTEXT]" in out.split("<|im_end|>")[0]  # within system tags
    assert out.rstrip().endswith("<|im_start|>assistant")          # generation prompt
    print("ok  test_render_chat_template_system_and_memory_inside_tags")


def test_coerce_param_types():
    assert E.coerce_param("top_k", "10") == 10
    assert E.coerce_param("temperature", "1.15") == 1.15
    assert E.coerce_param("dynamic_temperature", "true") is True
    assert E.coerce_param("temperature_last", "false") is False
    assert E.coerce_param("stop", "\\nUser:, ###") == ["\nUser:", "###"]
    assert E.coerce_param("dry_sequence_breakers", 'a, b') == "a, b"
    print("ok  test_coerce_param_types")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"\nAll {len(fns)} llm_engine tests passed.")

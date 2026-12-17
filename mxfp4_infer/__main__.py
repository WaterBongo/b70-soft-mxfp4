"""Greedy chat generation for a local Qwen3 MXFP4 model on Intel XPU."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

DEFAULT_MODEL = (Path.home() / "b70-mxfp4" / "models" /
                 "Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound")

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Name of the city"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
        },
    },
}
EXAMPLES = [
    ("Write a Python function called is_even that checks whether an integer "
     "is even. Return only the code and two short assert tests.", None),
    ("A shop had 37 apples, sold 12 and then received 3 boxes of 8 apples each. "
     "How many apples does it have now? Show the calculation in one sentence.", None),
    ("Use the weather tool to look up the current weather in Kyoto in Celsius.",
     [WEATHER]),
]


def read_tools(path):
    tools = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if isinstance(tools, dict):
        tools = tools.get("tools", [tools])
    if not isinstance(tools, list) or not tools:
        raise ValueError("expected a nonempty list of function definitions")
    for entry in tools:
        if not isinstance(entry, dict):
            raise ValueError("expected a JSON object for each function")
        fn = entry.get("function", entry)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("each function needs a name")
    return tools


def eos_ids(path, tok):
    config = path / "generation_config.json"
    eos = json.loads(config.read_text()).get("eos_token_id") if config.exists() else None
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.add(tok.eos_token_id)
    ids.discard(None)
    return sorted(ids)


def chat_ids(tok, prompt, tools):
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tools=tools,
        tokenize=False, add_generation_prompt=True,
    )
    return tok.encode(chat, add_special_tokens=False)


def live_decode(model, inputs, first, eos, count, draft_length, on_tokens=None):
    """Consume the pending first token. Stop at EOS, keeping it in the trace."""
    trace = [first.item()]
    if on_tokens:
        on_tokens(trace.copy())
    if trace[0] in eos or count == 1:
        return trace, []
    if draft_length:
        from .speculate import decode
        output, steps = decode(model, inputs, first, count-1, draft_length,
                               on_tokens=on_tokens, stops=eos)
        trace.extend(output.cpu()[0].tolist())
        return trace, steps
    for _ in range(count-1):
        first = model.forward(first).argmax(dim=-1, keepdim=True)
        token = first.item()
        trace.append(token)
        if on_tokens:
            on_tokens([token])
        if token in eos:
            break
    return trace, []


def speculation_stats(steps):
    proposed = sum(len(step["proposed"]) for step in steps)
    accepted = sum(step["accepted"] for step in steps)
    return dict(proposed=proposed, accepted=accepted,
                acceptance=accepted/proposed if proposed else None,
                replayed=sum(step["replayed"] for step in steps))


def generate(model, tok, prompt, tools, eos, count, draft_length=0):
    inputs = chat_ids(tok, prompt, tools)
    model.allocate(1, len(inputs) + count)
    ids = torch.tensor([inputs], device="xpu", dtype=torch.long)
    if draft_length:
        first = model.forward(ids).argmax(dim=-1, keepdim=True)
        trace, steps = live_decode(model, inputs, first, eos, count, draft_length)
    else:
        # Keep the original asynchronous greedy CLI and its uncut trace.
        tokens = []
        for _ in range(count):
            if tokens and hasattr(model, "predict"):
                ids = model.predict(ids)
            else:
                ids = model.forward(ids).argmax(dim=-1, keepdim=True)
            tokens.append(ids)
        trace = torch.cat(tokens, dim=1).cpu()[0].tolist()
    stop = next((i for i, token in enumerate(trace) if token in eos), len(trace))
    visible = trace[:stop]
    text = tok.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    result = {
        "prompt": prompt, "tools": tools, "prompt_token_ids": inputs,
        "token_ids": visible, "text": text, "raw_token_ids": trace,
        "finish_reason": "eos" if stop < len(trace) else "length",
    }
    if draft_length:
        result["speculation"] = dict(draft_length=draft_length, steps=steps,
                                     **speculation_stats(steps))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prompt", help="User message to render with the model's chat template")
    task.add_argument("--examples", action="store_true", help="Run coding, arithmetic and tool prompts")
    parser.add_argument("--tools", type=Path, help="JSON functions for --prompt. Calls are printed only.")
    parser.add_argument("--offload", action="store_true", help="Stream expert weights from host memory")
    parser.add_argument("--native", action="store_true",
                        help="Use M5 packed MXFP8 attention and the native resident decoder")
    parser.add_argument("--cache-slots", type=int, default=16, help="Resident expert slots per layer")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--spec-decode", action="store_true",
                        help="Use prompt lookup and batched target verification")
    parser.add_argument("--draft-length", type=int, choices=(4, 8),
                        help="Maximum speculative proposal length (default 4)")
    parser.add_argument("--output", type=Path, help="Save prompts, token traces and responses as JSON")
    args = parser.parse_args()
    if args.draft_length and not args.spec_decode:
        parser.error("--draft-length requires --spec-decode")
    if args.native and args.offload:
        parser.error("native decode requires resident weights. Omit --offload")
    if args.spec_decode and args.offload:
        parser.error("speculation requires resident weights. Omit --offload")
    draft_length = (args.draft_length or 4) if args.spec_decode else 0
    if args.max_new_tokens < 1 or args.cache_slots < 0:
        parser.error("use a positive generation length and a nonnegative cache size")
    if args.examples and args.tools:
        parser.error("--examples provides its own tool. Use --prompt for custom --tools.")
    try:
        tools = read_tools(args.tools) if args.tools else None
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read --tools file ({exc})")
    requests = EXAMPLES if args.examples else [(args.prompt, tools)]

    from mxfp4_infer import Model
    path = args.model.expanduser().resolve()
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    eos = eos_ids(path, tok)
    if args.native:
        from .speed import SpeedModel
        model = SpeedModel(path)
    else:
        model = Model(path, offload=args.offload, cache_slots=args.cache_slots, variant="auto")
    results = []
    for prompt, functions in requests:
        if args.examples:
            print(f"\nUser\n{prompt}\n\nAssistant", flush=True)
        result = generate(model, tok, prompt, functions, eos, args.max_new_tokens, draft_length)
        print(result["text"], flush=True)
        results.append(result)
    if args.output:
        record = {
            "model": str(path), "native": args.native, "offload": args.offload, "cache_slots": args.cache_slots,
            "max_new_tokens": args.max_new_tokens, "eos_token_ids": eos, "results": results,
        }
        args.output.expanduser().write_text(json.dumps(record, indent=2, ensure_ascii=False)
                                            + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

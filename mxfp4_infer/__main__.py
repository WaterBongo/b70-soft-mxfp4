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


def generate(model, tok, prompt, tools, eos, count):
    inputs = chat_ids(tok, prompt, tools)
    model.allocate(1, len(inputs) + count)
    ids = torch.tensor([inputs], device="xpu", dtype=torch.long)
    tokens = []
    for _ in range(count):
        ids = model.forward(ids).argmax(dim=-1, keepdim=True)
        tokens.append(ids)

    # Transfer once, after all feedback steps. Preserve the uncut trace for
    # replay, but never display the synthetic continuation after a stop token.
    trace = torch.cat(tokens, dim=1).cpu()[0].tolist()
    stop = next((i for i, token in enumerate(trace) if token in eos), len(trace))
    visible = trace[:stop]
    text = tok.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return {
        "prompt": prompt, "tools": tools, "prompt_token_ids": inputs,
        "token_ids": visible, "text": text, "raw_token_ids": trace,
        "finish_reason": "eos" if stop < len(trace) else "length",
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prompt", help="User message to render with the model's chat template")
    task.add_argument("--examples", action="store_true", help="Run coding, arithmetic and tool prompts")
    parser.add_argument("--tools", type=Path, help="JSON functions for --prompt. Calls are printed only.")
    parser.add_argument("--offload", action="store_true", help="Stream expert weights from host memory")
    parser.add_argument("--cache-slots", type=int, default=16, help="Resident expert slots per layer")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, help="Save prompts, token traces and responses as JSON")
    args = parser.parse_args()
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
    model = Model(path, offload=args.offload, cache_slots=args.cache_slots, variant="auto")
    results = []
    for prompt, functions in requests:
        if args.examples:
            print(f"\nUser\n{prompt}\n\nAssistant", flush=True)
        result = generate(model, tok, prompt, functions, eos, args.max_new_tokens)
        print(result["text"], flush=True)
        results.append(result)
    if args.output:
        record = {
            "model": str(path), "offload": args.offload, "cache_slots": args.cache_slots,
            "max_new_tokens": args.max_new_tokens, "eos_token_ids": eos, "results": results,
        }
        args.output.expanduser().write_text(json.dumps(record, indent=2, ensure_ascii=False)
                                            + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

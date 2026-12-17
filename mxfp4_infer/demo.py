"""Stream one prompt three ways, using a fresh worker per mode to free VRAM and pinned RAM."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer

from .__main__ import DEFAULT_MODEL, chat_ids, eos_ids, live_decode, speculation_stats

MODES = {
    "resident": "Resident greedy",
    "offload": "Offloaded greedy with 16 expert slots per layer",
    "spec": "Resident speculative with four-token drafts",
}
PROMPT = """Edit this Python function to count only words longer than two letters.
Keep the function name and return only the revised code.

def count_words(lines):
    counts = {}
    for line in lines:
        for word in line.lower().split():
            counts[word] = counts.get(word, 0) + 1
    return counts"""


class Display:
    """Decode complete UTF-8 spans only. Include terminal I/O in the wall time."""

    def __init__(self, tok, stops):
        self.tok = tok
        self.stops = stops
        self.ids = []
        self.text = ""
        self.first_ns = None

    def render(self, final=False):
        text = self.tok.decode(self.ids, skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
        if not final:
            text = text.rstrip("\ufffd")
        if not text.startswith(self.text):
            raise RuntimeError("tokenizer changed already displayed text")
        if text != self.text:
            print(text[len(self.text):], end="", flush=True)
            self.text = text

    def __call__(self, tokens):
        for token in tokens:
            if token in self.stops:
                break
            self.ids.append(token)
        self.render()
        if self.first_ns is None:
            torch.xpu.synchronize()
            self.first_ns = perf_counter_ns()


@torch.inference_mode()
def worker(args):
    from . import Model
    path = args.model.expanduser().resolve()
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    inputs = chat_ids(tok, args.prompt, None)
    eos = eos_ids(path, tok)
    k = 4 if args.worker == "spec" else 0
    if k:
        from . import speculate  # import before measuring, like the model and tokenizer
    print(f"\n{MODES[args.worker]}\nLoading checkpoint…", flush=True)
    torch.xpu.synchronize()
    torch.xpu.reset_peak_memory_stats()
    model = Model(path, offload=args.worker == "offload", cache_slots=16, variant="auto")
    model.allocate(1, len(inputs) + args.max_new_tokens + k)
    ids = torch.tensor([inputs], device=model.device, dtype=torch.long)
    display = Display(tok, eos)
    torch.xpu.synchronize()
    load_peak = torch.xpu.max_memory_allocated()
    torch.xpu.reset_peak_memory_stats()
    print("Assistant", flush=True)
    torch.xpu.synchronize()
    start = perf_counter_ns()
    first = model.forward(ids).argmax(-1, keepdim=True)
    trace, steps = live_decode(model, inputs, first, eos, args.max_new_tokens, k, display)
    display.render(final=True)
    torch.xpu.synchronize()
    end = perf_counter_ns()
    print()
    stopped = trace[-1] in eos
    if (trace[:-1] if stopped else trace) != display.ids or any(i in eos for i in trace[:-1]):
        raise RuntimeError("stream and generated tokens disagree")
    n = len(display.ids)
    seconds = (end-start)/1e9
    decode = (end-display.first_ns)/1e9
    result = dict(mode=args.worker, prompt_ids=inputs, token_ids=display.ids,
                  raw_token_ids=trace, text=display.text, finish_reason="eos" if stopped else "length",
                  wall_s=seconds, first_token_ms=(display.first_ns-start)/1e6,
                  visible_tokens_per_s=n/seconds, decode_s=decode,
                  decode_tokens_per_s=(n-1)/decode if n > 1 else None,
                  peak_allocated_bytes=torch.xpu.max_memory_allocated(),
                  peak_reserved_bytes=torch.xpu.max_memory_reserved(),
                  load_peak_allocated_bytes=load_peak)
    if k:
        result["speculation"] = dict(draft_length=k, steps=steps, **speculation_stats(steps))
    return result


def summary(row):
    rate = row["decode_tokens_per_s"]
    speed = f"{rate:.2f}" if rate is not None else "n/a"
    print(f"{len(row['token_ids'])} visible tokens, {row['finish_reason']} stop, "
          f"{row['first_token_ms']:.1f} ms to first token")
    print(f"{row['visible_tokens_per_s']:.2f} tok/s including prefill, "
          f"{speed} tok/s after first token")
    print(f"Peak XPU memory during generation {row['peak_allocated_bytes']/2**30:.2f} GiB allocated, "
          f"{row['peak_reserved_bytes']/2**30:.2f} GiB reserved")
    if "speculation" in row:
        s = row["speculation"]
        ratio = f"{s['acceptance']:.1%}" if s["proposed"] else "no proposals"
        print(f"Accepted {s['accepted']} of {s['proposed']} draft tokens ({ratio}), "
              f"{s['replayed']} single-token target calls")


def compare(args):
    print("One live request per mode. Rates include synchronization, token transfer, "
          "detokenization and printing. They exclude model load and KV allocation. "
          "EOS stops generation and does not count as visible text.", flush=True)
    print(f"\nUser\n{args.prompt}", flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mode in MODES:
            # Process exit releases native queues, pinned expert banks and both
            # the live and cached allocations of the XPU allocator.
            result = Path(tmp) / f"{mode}.json"
            subprocess.run([sys.executable, "-u", "-m", "mxfp4_infer.demo",
                            "--worker", mode, "--model", str(args.model),
                            "--prompt=" + args.prompt, "--max-new-tokens", str(args.max_new_tokens),
                            "--output", str(result)], check=True)
            row = json.loads(result.read_text())
            if rows:
                if row["prompt_ids"] != rows[0]["prompt_ids"]:
                    raise RuntimeError("mismatched chat inputs")
                same = row["raw_token_ids"] == rows[0]["raw_token_ids"]
                row["matches_resident_greedy"] = same
                print("Token IDs match resident greedy." if same else
                      "Token IDs differ from resident greedy.", flush=True)
            rows.append(row)
    return dict(model=str(args.model.expanduser().resolve()), prompt=args.prompt,
                max_new_tokens=args.max_new_tokens, results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", type=Path, help="Optional JSON record for all three modes")
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("expected positive --max-new-tokens")
    if args.worker:
        record = worker(args)
        summary(record)
    else:
        record = compare(args)
    if args.output:
        args.output.expanduser().write_text(json.dumps(record, indent=2, ensure_ascii=False,
                                                       allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

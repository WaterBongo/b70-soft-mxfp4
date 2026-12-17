"""Independent full-model replay. Rates count all rows and exclude prefill.

The first generated token belongs to TTFT. Each timed continuation consumes
the previous greedy token and chooses the next, including after an EOS token.
Wall time includes synchronization. Host intervals overlap execution. The
separate current-stream event partition includes idle gaps and dependencies.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer

STEPS = 16
FLUSH_BYTES = 64 * 1024**2
GROUPS = ("dense", "attention", "moe", "other")
TOPICS = (
    ("a mountain weather station", "temperature", "degrees"),
    ("a neighborhood bakery", "loaves baked", "loaves"),
    ("a bicycle repair shop", "waiting time", "minutes"),
    ("a university library", "visitors", "people"),
    ("a community garden", "tomato harvest", "kilograms"),
    ("a rail operator", "train delays", "minutes"),
    ("a solar energy cooperative", "daily generation", "kilowatt hours"),
    ("a mobile clinic", "appointments", "visits"),
)
TASKS = (
    "Summarize these observations in two sentences.",
    "List three questions that would help explain the differences.",
    "What should the team measure next and why?",
    "Write a short note to the manager about these records.",
)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def prompts(tok, batch, size, trial):
    rows = []
    for row in range(batch):
        key = 8 * trial + row
        place, quantity, unit = TOPICS[(trial + row) % len(TOPICS)]
        head = f"Review report {key} from {place}. The staff tracked {quantity}.\n"
        tail = tok.encode("\n" + TASKS[(trial + row) % len(TASKS)], add_special_tokens=False)
        lines = [f"On day {day}, staff recorded {10 + (key*43 + day*17) % 73} {unit}. "
                 f"The team checked the record against the previous week's log."
                 for day in range(1, size // 10 + 2)]
        body = tok.encode(head + "\n".join(lines), add_special_tokens=False)
        ids = body[:size - len(tail)] + tail
        check(len(ids) == size, "prompt length mismatch")
        rows.append(ids)
    check(len(set(map(tuple, rows))) == batch, "duplicate input rows")
    return torch.tensor(rows, dtype=torch.long)


def begin(model, flush):
    model.reset()
    check(model.position == 0, "reset did not rewind KV")
    flush.zero_()
    torch.xpu.synchronize()
    torch.xpu.reset_peak_memory_stats()


def forward(model, ids, pos, vocab):
    y = model.forward(ids)
    check(y.device == ids.device and y.dtype == torch.float32 and
          y.shape == (len(ids), vocab), "expected full FP32 last-token logits on XPU")
    check(type(model.position) is int and model.position == pos, "incorrect KV position")
    return y


def validate(outputs):
    check(len({y.data_ptr() for y in outputs}) == len(outputs), "aliased step outputs")
    check(torch.stack([torch.isfinite(y).all() for y in outputs]).all().item(),
          "nonfinite logits")
    if outputs[0].size(0) > 1:
        for y in outputs:
            z = y.cpu()
            check(len({r.numpy().tobytes() for r in z}) == len(z), "duplicate logits rows")


def probe(model, tok, flush, vocab):
    # Reuse both input addresses and KV allocation with a different row order.
    # A shared continuation must follow the corresponding distinct histories.
    b = 8
    model.allocate(b, 33)
    histories = prompts(tok, b, 32, 71)
    buf = torch.empty_like(histories, device="xpu")
    tail = torch.full((b, 1), tok.encode(" Now", add_special_tokens=False)[-1],
                      dtype=torch.long, device="xpu")
    outputs = []
    for order in (histories, histories.flip(0)):
        buf.copy_(order)
        begin(model, flush)
        prefix = forward(model, buf, 32, vocab)
        after = forward(model, tail, 33, vocab)
        torch.xpu.synchronize()
        validate([prefix, after])
        outputs.append(after.cpu())
    a, b_rev = outputs
    distances = torch.cdist(a, b_rev.flip(0))
    target = torch.arange(b)
    check(torch.equal(distances.argmin(0), target) and
          torch.equal(distances.argmin(1), target), "same-tail KV permutation failed")
    return {"batch": b, "prefix": 32, "max_matched_l2": distances.diag().max().item(),
            "min_unmatched_l2": distances[~torch.eye(b, dtype=torch.bool)].min().item()}


def misses(engines):
    if not engines:
        return None
    return sum(e.misses for e in engines)


def replay(model, prompt, flush, vocab, engines):
    b, length = prompt.shape
    ids = prompt.to("xpu")
    begin(model, flush)
    start = perf_counter_ns()
    first = forward(model, ids, length, vocab)
    token = first.argmax(-1, keepdim=True)
    submitted = perf_counter_ns()
    torch.xpu.synchronize()
    end = perf_counter_ns()

    outputs, tokens, counts = [first], [token], [misses(engines)]
    t0 = perf_counter_ns()
    for j in range(STEPS):
        y = forward(model, token, length + j + 1, vocab)
        token = y.argmax(-1, keepdim=True)
        tokens.append(token)
        outputs.append(y)
        counts.append(misses(engines))
    t1 = perf_counter_ns()
    torch.xpu.synchronize()
    t2 = perf_counter_ns()
    peak = torch.xpu.max_memory_allocated()
    reserved = torch.xpu.max_memory_reserved()
    validate(outputs)
    check(torch.equal(ids.cpu(), prompt), "prompt changed")
    trace = torch.cat(tokens, 1).cpu()
    check(trace.shape == (b, STEPS + 1) and trace.dtype == torch.long, "token trace shape")
    return dict(prompt_sha256=hashlib.sha256(prompt.numpy().tobytes()).hexdigest(),
                ttft_ms=(end-start)/1e6, ttft_submit_ms=(submitted-start)/1e6,
                decode_ms=(t2-t0)/1e6, decode_submit_ms=(t1-t0)/1e6,
                tokens_per_s=b*STEPS*1e9/(t2-t0), steps_per_s=STEPS*1e9/(t2-t0),
                peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                position=model.position, token_ids=trace.tolist(),
                expert_misses=counts if engines else None)


def diagnostic(model, prompt, flush, vocab, engines):
    ids = prompt.to("xpu")
    begin(model, flush)
    first = forward(model, ids, ids.size(1), vocab)
    token = first.argmax(-1, keepdim=True)
    torch.xpu.synchronize()
    marks = []
    stream = torch.xpu.current_stream()

    def mark(group):
        event = torch.xpu.Event(enable_timing=True)
        event.record(stream)
        marks.append((group, event))

    model.mark = mark
    try:
        t0 = perf_counter_ns()
        mark("other")
        y = forward(model, token, ids.size(1) + 1, vocab)
        mark("other")
        token = y.argmax(-1, keepdim=True)
        mark(None)
        t1 = perf_counter_ns()
        torch.xpu.synchronize()
        t2 = perf_counter_ns()
    finally:
        model.mark = None
    validate([first, y])
    check({g for g, _ in marks[1:-2]} == set(GROUPS), "missing component marks")
    totals = dict.fromkeys(GROUPS, 0.0)
    intervals = []
    for (group, start), (_, end) in zip(marks, marks[1:]):
        ms = start.elapsed_time(end)
        check(ms >= 0, "negative stream interval")
        totals[group] += ms
        intervals.append([group, ms])
    return dict(component_ms=totals, intervals_ms=intervals,
                stream_ms=marks[0][1].elapsed_time(marks[-1][1]),
                wall_ms=(t2-t0)/1e6, submit_ms=(t1-t0)/1e6,
                expert_misses=misses(engines), token_ids=token.cpu().tolist())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--variant", default="auto")
    args = parser.parse_args()
    torch.set_num_threads(4)
    from mxfp4_infer import Model
    path = args.model_dir.resolve()
    config = json.loads((path / "config.json").read_text())
    vocab = config["vocab_size"]
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    model = Model(path, offload=args.offload, cache_slots=16, variant=args.variant)
    model.mark = None
    layers = list(model.layers)
    check(len(layers) == config["num_hidden_layers"], "layer count")
    engines = [layer.engine for layer in layers] if args.offload else []
    flush = torch.empty(FLUSH_BYTES, device="xpu", dtype=torch.uint8)
    warm, reps = (1, 3) if args.offload else (2, 5)
    cases = [(1, 128), (8, 128)] if args.offload else [(1, 128), (1, 512), (1, 2048), (8, 128)]
    report = dict(model=str(path), variant=args.variant, offload=args.offload, cache_slots=16,
                  torch_version=torch.__version__, device=torch.xpu.get_device_name(),
                  steps=STEPS, warmups=warm, repetitions=reps, flush_bytes=FLUSH_BYTES,
                  kv_probe=probe(model, tok, flush, vocab), cases=[])
    for batch, size in cases:
        model.allocate(batch, size + STEPS)
        check(model.position == 0, "allocate did not reset KV")
        samples = []
        for trial in range(warm + reps):
            row = replay(model, prompts(tok, batch, size, trial + 2 - warm), flush, vocab, engines)
            if trial >= warm:
                samples.append(row)
        check(len({s["prompt_sha256"] for s in samples}) == reps, "repeated measured input")
        keys = ("ttft_ms", "ttft_submit_ms", "decode_ms", "decode_submit_ms",
                "tokens_per_s", "steps_per_s")
        summary = {k: median(s[k] for s in samples) for k in keys}
        peaks = {k: max(s[k] for s in samples)
                 for k in ("peak_allocated_bytes", "peak_reserved_bytes")}
        diag = diagnostic(model, prompts(tok, batch, size, warm + reps), flush, vocab, engines)
        report["cases"].append(dict(batch=batch, prompt_tokens=size, median=summary,
                                    peaks=peaks, samples=samples, diagnostic=diag))
        print(batch, size, summary, peaks, diag["component_ms"], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

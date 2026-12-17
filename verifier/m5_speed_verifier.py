"""M5 single-B70 gates. Run via scripts/run_m5.sh under the common GPU lock.

TG counts post-first, emitted IDs. Each timing includes final synchronization.
The M4 reference is the pinned dequantization of this checkpoint, never M4's
compressed resident scores. No candidate sees reference logits or draft oracles.
"""
import argparse
import fcntl
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer

from verifier import m3_timing, m4_eval_verifier as m4, m4_spec_eval as spec

PREFIXES, BATCHES, LENGTHS, KS = (128, 512, 2048), (1, 8, 16), (128, 512), (4, 8)
MODES = ("prefill", "serial", "trace", "audit", "b1", "b8", "b16", "code")
REPS = 3
REFERENCE = Path("benchmarks/m4_results/reference.json")
LOGIT_HASH = "9ea7d5b5530d8d92dd8b3dcbbeae88a97a1c4149430561af37b103d51cb32f8c"
require = spec.require


def digest_ids(ids):
    return sha256(ids.cpu().numpy().astype("<i8").tobytes()).hexdigest()


class Teacher:
    """Force all 8192 teacher-forced positions through the single-row decoder."""
    def __init__(self, model):
        self.model = model
        self.allocate, self.reset = model.allocate, model.reset

    def forward(self, ids, *, all_logits):
        require(all_logits, "all token logits required")
        return torch.stack([self.model.forward(x) for x in ids.split(1, 1)], dim=1)


def quality(args, tok, model):
    reference = json.loads(REFERENCE.read_text())["corpus"]
    require(reference["logit_hash"] == LOGIT_HASH, "wrong reference")
    target = Teacher(model) if args.mode == "serial" else model
    stats = m4.corpus(args, tok, target)
    s = stats["summary"]
    ppl = reference["summary"]["perplexity"]
    delta = s["perplexity"] / ppl - 1
    return dict(corpus=stats, reference_ppl=ppl, relative_ppl_change=delta,
                passed=abs(delta) <= 0.001 and s["cosine"] >= 0.999)


def prefill(model, ids, flush):
    b, p = ids.shape
    model.allocate(b, p + max(LENGTHS) + max(KS) + 2)
    require(model.position == 0, "dirty cache")
    flush.zero_()
    torch.xpu.synchronize()
    for x in ids.split(512 // b, 1):
        y = model.forward(x.contiguous())
    require(model.position == p and y.shape == (b, m4.V) and
            torch.isfinite(y).all().item(), "bad prefill")
    return y.argmax(-1, keepdim=True)


def full(model, x):
    y = model.forward(x, all_logits=True)
    require(y.shape == (*x.shape, m4.V) and y.dtype == torch.float32 and
            y.device == x.device, "wrong logit geometry")
    return y


def predict(model, x, baseline):
    pos = model.position
    ids = full(model, x).argmax(-1) if baseline else model.predict(x)
    require(ids.shape == x.shape and ids.dtype == torch.long and ids.device == x.device
            and model.position == pos + x.size(1), "bad prediction or KV position")
    return ids


def probe(model, seed, baseline):
    from scripts.m3_diagnostics import trace
    require(os.getenv("ZE_ENABLE_TRACING_LAYER") == "1", "tracing disabled")
    rng = torch.Generator().manual_seed(seed)
    rows = []
    forward = model.forward
    for b in BATCHES:
        model.allocate(b, 2570)
        if b == 1:
            for n in (128, 512):
                x = torch.randint(1, 150000, (1, n), generator=rng).to(model.device)
                model.forward = lambda t: forward(t, all_logits=True)
                try:
                    _, data = trace(model, x)
                finally:
                    model.forward = forward
                rows.append(dict(batch=b, start=0, length=n, path="all_logits", **data))
                model.reset()
        for n in [512 // b] * (2048 // (512 // b)) + [1]:
            pos = model.position
            x = torch.randint(1, 150000, (b, n), generator=rng).to(model.device)
            if pos in (0, 512 // b, 2048 - 512 // b, 2048):
                _, data = trace(model, x)
                rows.append(dict(batch=b, start=pos, length=n, path="logits", **data))
            else:
                forward(x)
        for n in (range(1, 10) if b == 1 else (1,)):
            pos = model.position
            x = torch.randint(1, 150000, (b, n), generator=rng).to(model.device)
            if baseline:
                model.forward = lambda t: forward(t, all_logits=True).argmax(-1)
            else:
                model.forward = model.predict
            try:
                _, data = trace(model, x)
            finally:
                model.forward = forward
            rows.append(dict(batch=b, start=pos, length=n, path="predict", **data))
            print(b, n, data["kernels"], data["max_spill"], flush=True)
    return dict(probes=rows, passed=all(r["kernels"] >= 48 and r["max_spill"] == 0 for r in rows))


def audit(model, tok, seed, baseline):
    # M4 inspects inputs, target argmaxes, rollback and continuation on fresh
    # code, RAG and general prompts, including genuine rejections and fallbacks.
    result = spec.run(model, tok, seed, audit=True)
    require(result["passed"], "M4 transcript audit failed")
    rng = torch.Generator().manual_seed(seed)
    checks = []
    for b in BATCHES:
        model.allocate(b, 2570)
        for p in (127, 512, 2048):
            model.reset()
            ids = torch.randint(1, 150000, (b, p), generator=rng).to(model.device)
            for part in ids.split(512 // b, 1):
                model.forward(part.contiguous())
            for n in (range(1, 10) if b == 1 else (1,)):
                x = torch.randint(1, 150000, (b, n), generator=rng).to(model.device)
                single = torch.cat([full(model, t.contiguous()) for t in x.split(1, 1)], dim=1)
                model.rewind(p)
                grouped = full(model, x)
                require(torch.isfinite(single).all().item() and torch.equal(single, grouped),
                        f"grouped logits differ at B={b} P={p} S={n}")
                model.rewind(p)
                got = predict(model, x, baseline)
                require(torch.equal(got, single.argmax(-1)), "native argmax mismatch")
                model.rewind(p)
                checks.append(dict(batch=b, prefix=p, rows=n, hash=digest_ids(got)))
    return dict(transcripts=result, equivalence=checks, passed=True)


def code(tok, p, seed):
    # A length-matched source edit with a real change in the first function.
    # Fill the prompt with complete definitions, then pad a source comment.
    header = ("Change only the factor 17 to 19 in the first function. Copy every "
              "other line unchanged. Return the complete Python file, no prose.\n\n")
    body = ""
    for i in range(128):
        fn = (f"def amount_{i}(quantity, fee):\n"
              f"    subtotal = quantity * {17 + i}\n"
              f"    return subtotal + fee\n\n")
        trial = header + body + fn + f"# revision {seed}"
        chat = tok.apply_chat_template([dict(role="user", content=trial)],
                                       tokenize=True, add_generation_prompt=True)
        if len(chat) > p:
            break
        body += fn
        best = chat
    require(body and len(best) <= p, "code fixture overflow")
    return torch.tensor([[tok.encode(" ", add_special_tokens=False)[0]] * (p - len(best)) + best])


def generate(model, prompt, first, count, k, baseline):
    from mxfp4_infer.speculate import Lookup
    if not k:
        tokens, x = [], first
        for _ in range(count):
            x = predict(model, x, baseline)
            tokens.append(x)
        return torch.cat(tokens, dim=1), {}
    index = Lookup([*prompt, first.item()])
    output, stats = [], dict(proposed=0, accepted=0, calls=0, groups=0, rejected=0)
    while len(output) < count:
        pos = model.position
        draft = index.draft(min(k, count - len(output) - 1))
        require(len(draft) <= k, "overlong proposal")
        x = first.new_tensor([[index.history[-1], *draft]])
        predicted = predict(model, x, baseline)[0].tolist()
        hits = 0
        while hits < len(draft) and predicted[hits] == draft[hits]:
            hits += 1
        emitted = predicted[:hits+1]
        model.rewind(pos + len(emitted))
        output.extend(emitted)
        index.extend(emitted)
        stats["calls"] += 1
        stats["groups"] += bool(draft)
        stats["proposed"] += len(draft)
        stats["accepted"] += hits
        stats["rejected"] += hits < len(draft)
    return first.new_tensor([output]), stats


def speed(model, tok, mode, seed, baseline, checkpoint):
    require(not os.getenv("ZE_ENABLE_TRACING_LAYER"), "tracing during timing")
    is_code = mode == "code"
    b = 1 if is_code else int(mode[1:])
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=model.device)
    rows = []
    for p in PREFIXES:
        prompt = code(tok, p, seed) if is_code else m3_timing.prompts(tok, b, p, seed)
        require(prompt.shape == (b, p), "wrong prompt length")
        ids = prompt.to(model.device)
        first = prefill(model, ids, flush)
        initial = first.clone()
        # Untimed oracle includes the entire long continuation and KV suffix.
        # It always uses full logits and PyTorch argmax, never fused predictions.
        x, tokens = first, []
        for _ in range(max(LENGTHS) + 2):
            x = full(model, x).argmax(-1)
            tokens.append(x)
        oracle = torch.cat(tokens, dim=1).cpu()
        modes = [0, *KS] if is_code else [0]
        cpu_ids = prompt[0].tolist()
        for steps in LENGTHS:
            samples = {k: [] for k in modes}
            for rep in range(-1, REPS):
                r = max(rep, 0) % len(modes)
                for k in modes[r:] + modes[:r]:
                    work = 32 if rep == -1 else steps
                    model.rewind(p)
                    torch.xpu.synchronize()
                    start = perf_counter_ns()
                    out, metrics = generate(model, cpu_ids, first, work, k, baseline)
                    torch.xpu.synchronize()
                    ns = perf_counter_ns() - start
                    require(model.position == p + work and out.shape == (b, work)
                            and torch.equal(first, initial), "invalid output, cache or first ID")
                    tail = out[:, -1:].contiguous()
                    suffix = []
                    for _ in range(2):
                        tail = full(model, tail).argmax(-1)
                        suffix.append(tail)
                    got = torch.cat([out, *suffix], dim=1).cpu()
                    require(torch.equal(got, oracle[:, :work+2]),
                            f"greedy or suffix mismatch B={b} P={p} tg={work} k={k}")
                    if rep >= 0:
                        samples[k].append(dict(rep=rep, ns=ns, **metrics))
            for k in modes:
                runs = samples[k]
                require(len(runs) == REPS and all(t["ns"] > 0 for t in runs), "missing trials")
                if k:
                    require(all(t["groups"] and t["calls"] + t["accepted"] == steps
                                for t in runs), "missing grouped verification")
                rate = b * steps * 1e9 / median(t["ns"] for t in runs)
                rows.append(dict(batch=b, prompt=p, tg=steps, k=k, trials=runs,
                                 prompt_hash=digest_ids(prompt), first=first.flatten().tolist(),
                                 output_with_suffix_hash=digest_ids(oracle[:, :steps+2]),
                                 tokens_per_s=rate))
                print(mode, p, steps, k, round(rate, 3), flush=True)
            checkpoint(rows)
    require(len(rows) == (18 if is_code else 6), "incomplete matrix")
    return dict(rows=rows, passed=True)


def weights(model, baseline):
    sizes = dict(attention=0, router=0, all_experts=0, norms=model.final_norm.nbytes,
                 head=model.lm_head.nbytes, embedding=model.embed.nbytes)
    for layer in model.layers:
        require(layer.fused and layer.engine is None, "expected resident fused target")
        attn = (layer.qkv, layer.o.w) if baseline else (*layer.qkv, *layer.o)
        if not baseline:
            require(len(attn) == 4 and all(t.dtype == torch.uint8 for t in attn),
                    "expected native MXFP8")
        sizes["attention"] += sum(t.nbytes for t in attn)
        sizes["router"] += layer.router.nbytes
        sizes["all_experts"] += sum(t.nbytes for t in (*layer.bank.gate_up, *layer.bank.down))
        sizes["norms"] += sum(t.nbytes for t in (layer.pre, layer.post, layer.qnorm, layer.knorm))
    require(sizes["attention"] == 48 * 2048 * 9216 * (64 if baseline else 33) // 32
            and sizes["head"] == 2 * 2048 * m4.V and sizes["router"] == 48 * 2048 * 128 * 2
            and sizes["all_experts"] == 48 * 128 * 3 * 2048 * 768 * 17 // 32, "bad weight count")
    return sizes


@torch.inference_mode()
def main(a):
    require(__debug__ and os.fstat(9).st_ino == os.stat("/tmp/b70-mxfp4-gpu.lock").st_ino,
            "run under the shared hardware lock with assertions enabled")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("M5_", "M4_", "M3_", "M2B_", "M2_", ""):
        subprocess.run(["sha256sum", "-c", f"verifier/{name}VERIFIER.sha256"], check=True)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(str(a.path), local_files_only=True)
    if a.baseline:
        from mxfp4_infer import Model
    else:
        from mxfp4_infer.speed import SpeedModel as Model
    model = Model(a.path)
    require(len(model.layers) == 48 and model.config["vocab_size"] == m4.V
            and model.device == torch.device("xpu:0"), "wrong model")
    out = dict(mode=a.mode, baseline=a.baseline, seed=a.seed, complete=False, passed=False,
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               device=torch.xpu.get_device_name(0), torch=torch.__version__,
               weight_bytes=weights(model, a.baseline))
    require("B70" in out["device"], "expected Arc Pro B70")
    if a.mode in ("prefill", "serial"):
        result = quality(a, tok, model)
    elif a.mode == "trace":
        result = probe(model, a.seed, a.baseline)
    elif a.mode == "audit":
        result = audit(model, tok, a.seed, a.baseline)
    else:
        result = speed(model, tok, a.mode, a.seed, a.baseline,
                       lambda rows: m4.write(a.output, dict(out, rows=rows)))
    torch.xpu.synchronize()
    out.update(result, complete=True, peak_allocated=torch.xpu.max_memory_allocated(),
               peak_reserved=torch.xpu.max_memory_reserved())
    m4.write(a.output, out)
    require(out["passed"], "M5 gate failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.set_defaults(reference=REFERENCE, corpus=Path("models/m4-corpus/test.txt"))
    with torch.xpu.stream(torch.xpu.Stream()):
        main(parser.parse_args())

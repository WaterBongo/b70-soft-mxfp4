"""Supplementary synchronized request latencies, ending at EOS or 49 tokens."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer
from verifier.m4_spec_eval import FIXED, KS, REPS, STEPS, require


@torch.inference_mode()
def run(args):
    from mxfp4_infer import Model
    from mxfp4_infer.__main__ import chat_ids, eos_ids, live_decode, speculation_stats

    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    stops = eos_ids(args.model, tok)
    model = Model(args.model)
    flush = torch.empty(64*1024**2, device=model.device, dtype=torch.uint8)
    cases = []
    modes = [0, *KS]
    for index, (category, text) in enumerate(FIXED):
        case = dict(index=index, category=category, samples=[], summary={})
        cases.append(case)
        reference = None
        for rep in range(-1, REPS):
            order = modes if rep < 0 else modes[rep:] + modes[:rep]
            for k in order:
                flush.zero_()
                torch.xpu.synchronize()
                start = perf_counter_ns()
                ids = chat_ids(tok, text, None)
                model.allocate(1, len(ids)+STEPS+1)
                x = torch.tensor([ids], device=model.device)
                first = model.forward(x).argmax(-1, keepdim=True)
                torch.xpu.synchronize()
                boundary = perf_counter_ns()
                trace, steps = live_decode(model, ids, first, stops, STEPS+1, k)
                torch.xpu.synchronize()
                end = perf_counter_ns()
                stopped = trace[-1] in stops
                visible = trace[:-1] if stopped else trace
                out = tok.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                wall = perf_counter_ns()-start
                require(len(visible) > 1 and (stopped or len(trace) == STEPS+1)
                        and not set(trace[:-1]).intersection(stops), "early termination")
                require(model.position == len(ids)+len(trace)-1, "incorrect cache position")
                if reference is None:
                    require(k == 0, "missing independent greedy")
                    reference = trace
                    case.update(ids=ids, output=out, stopped=stopped, visible=len(visible))
                require(ids == case["ids"] and trace == reference and out == case["output"],
                        "EOS-aware greedy mismatch")
                case["samples"].append(dict(k=k, rep=rep, tokens=trace, wall_s=wall/1e9,
                                           first_s=(boundary-start)/1e9, decode_s=(end-boundary)/1e9,
                                           **speculation_stats(steps)))
        for k in modes:
            trials = [r for r in case["samples"] if r["rep"] >= 0 and r["k"] == k]
            case["summary"][str(k)] = {key: median(t[key] for t in trials)
                                        for key in ("wall_s", "first_s", "decode_s")}
        print(index, category, len(visible), stopped, flush=True)

    # Check only after all measurements so the target cannot use archived answers.
    spec = args.spec.read_bytes()
    archive = json.loads(spec)
    fixed = [c for c in archive["cases"] if not c["novel"]]
    require(archive["passed"] and not archive["mismatches"], "primary check failed")
    for c, a in zip(cases, fixed, strict=True):
        greedy = a["trials"][0]
        expected = [greedy["first"]] + greedy["token_ids"]
        live = c["samples"][0]["tokens"]
        require(c["ids"] == a["prompt_ids"] and expected[:len(live)] == live,
                "archived prefix changed")
    data = dict(passed=True, spec_sha256=sha256(spec).hexdigest(), cases=cases,
                summary=[], max_tokens=STEPS+1, repetitions=REPS)
    for cat in ("code", "rag", "general", "all"):
        group = [c for c in cases if cat in (c["category"], "all")]
        visible = sum(c["visible"] for c in group)
        for k in modes:
            total = sum(c["summary"][str(k)]["wall_s"] for c in group)
            decode = sum(c["summary"][str(k)]["decode_s"] for c in group)
            data["summary"].append(dict(category=cat, k=k, wall_s=total, visible=visible,
                                        visible_per_s=visible/total, decode_s=decode,
                                        visible_after_first_per_s=(visible-len(group))/decode))
    args.output.write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("spec", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for path in ("verifier/M4_VERIFIER.sha256", "scripts/M4_LIVE.sha256"):
        subprocess.run(["sha256sum", "-c", path], check=True)
    torch.set_num_threads(4)
    with torch.xpu.stream(torch.xpu.Stream()):
        run(args)

"""Supplemental M5 wall/submit probe. Run separately from scored trials."""
from pathlib import Path
import json, secrets, subprocess, sys
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer
from verifier.m5_speed_verifier import prefill, predict, m3_timing
from mxfp4_infer.speed import SpeedModel


@torch.inference_mode()
def measure():
    path = next(Path("models").glob("Qwen*"))
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = SpeedModel(path)
    seed = secrets.randbits(31)
    flush = torch.empty(64 << 20, device=model.device, dtype=torch.uint8)
    results = []
    for b in (1, 8, 16):
        p = 128
        prompt = m3_timing.prompts(tok, b, p, seed)
        first = prefill(model, prompt.to(model.device), flush)
        for n in (16, 128):
            for rep in range(-1, 3):
                model.rewind(p)
                x = first
                output = []
                torch.xpu.synchronize()
                start = perf_counter_ns()
                for _ in range(n):
                    x = predict(model, x, False)
                    output.append(x)
                submitted = perf_counter_ns()
                torch.xpu.synchronize()
                finish = perf_counter_ns()
                got = torch.cat(output, 1)
                if rep == -1:
                    reference = got
                else:
                    assert torch.equal(got, reference)
                    results.append(dict(batch=b, tg=n, rep=rep, submit_ms=(submitted-start)/1e6/n,
                                        wall_ms=(finish-start)/1e6/n))
    data = dict(seed=seed, rows=results, commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip())
    print(json.dumps(data, indent=1, allow_nan=False))


with torch.xpu.stream(torch.xpu.Stream()):
    measure()

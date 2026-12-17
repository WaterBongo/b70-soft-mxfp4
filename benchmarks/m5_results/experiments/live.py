"""Extra EOS-aware CLI control. Locked long trials keep their fixed budgets."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer
from mxfp4_infer.__main__ import eos_ids, live_decode
from mxfp4_infer.speed import SpeedModel
from verifier.m5_speed_verifier import code, digest_ids, prefill


@torch.inference_mode()
def main(root):
    path = next(Path("models").glob("Qwen*"))
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = SpeedModel(path)
    stops = eos_ids(path, tok)
    flush = torch.empty(64 << 20, device=model.device, dtype=torch.uint8)
    rows = []
    # The program never receives a completion length or reference output.
    for p in (128, 512):
        prompt = code(tok, p, 42317)
        inputs = prompt[0].tolist()
        first = prefill(model, prompt.to(model.device), flush)
        oracle = None
        modes = [0, 4, 8]
        for rep in (-1, 0, 1, 2):
            i = max(0, rep)
            for k in modes[i:] + modes[:i]:
                model.rewind(p)
                torch.xpu.synchronize()
                start = perf_counter_ns()
                tokens, blocks = live_decode(model, inputs, first, stops, 513, k)
                torch.xpu.synchronize()
                ns = perf_counter_ns() - start
                if oracle is None:
                    oracle = tokens
                count = len(tokens) - 1
                assert tokens == oracle and model.position == p + count
                assert tokens[-1] in stops and not set(tokens[:-1]).intersection(stops)
                assert 0 < count <= 512
                if rep >= 0:
                    rows.append(dict(prompt=p, k=k, rep=rep, ns=ns, post_first=count,
                                     output_hash=digest_ids(torch.tensor(tokens)),
                                     iterations=len(blocks) if k else count))
    result = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  seed=42317, rows=rows, passed=True)
    print(json.dumps(result, indent=1, allow_nan=False))


with torch.xpu.stream(torch.xpu.Stream()):
    main(Path(sys.argv[1]))

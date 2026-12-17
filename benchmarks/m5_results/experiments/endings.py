"""Locate EOS in the fixed-work code continuations, outside all timing."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer
from mxfp4_infer.__main__ import eos_ids
from mxfp4_infer.speed import SpeedModel
from verifier.m5_speed_verifier import code, generate, prefill, digest_ids


@torch.inference_mode()
def check(root):
    path = next(Path("models").glob("Qwen*"))
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = SpeedModel(path)
    stops = eos_ids(path, tok)
    flush = torch.empty(64 << 20, device=model.device, dtype=torch.uint8)
    results = []
    for p in (128, 512, 2048):
        prompt = code(tok, p, 42317)
        first = prefill(model, prompt.to(model.device), flush)
        ids, _ = generate(model, prompt[0].tolist(), first, 514, 0, False)
        outputs = [first.item(), *ids.cpu()[0].tolist()]
        first_eos = next((i for i, t in enumerate(outputs) if t in stops), None)
        results.append(dict(prompt=p, first=first.item(), first_eos_index=first_eos,
                            prompt_hash=digest_ids(prompt), ids=outputs[1:],
                            hashes={n: digest_ids(ids[:, :n+2]) for n in (128, 512)},
                            text=tok.decode(outputs[:first_eos], skip_special_tokens=False)))
    print(json.dumps(dict(eos=stops, rows=results), indent=1))


with torch.xpu.stream(torch.xpu.Stream()):
    check(Path(sys.argv[1]))

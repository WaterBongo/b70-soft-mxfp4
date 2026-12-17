"""Supplement M5 with B8/B16 teacher forcing through the batched GQA path."""
import argparse
import fcntl
import os
from pathlib import Path
import secrets
import subprocess

import torch
from transformers import AutoTokenizer

from mxfp4_infer.speed import SpeedModel
from verifier import m5_speed_verifier as gate


class BatchTeacher:
    """Restore M4 window order after one native B-row call per token."""
    def __init__(self, model, tokens, batch):
        self.prompts = tokens[:-1].view(16, 512)
        self.window = 0
        self.raw = torch.empty((16, 512, gate.m4.V), dtype=torch.bfloat16, pin_memory=True)
        model.allocate(batch, 512)
        for j in range(0, 16, batch):
            model.reset()
            for t, x in enumerate(self.prompts[j:j+batch].split(1, 1)):
                y = model.forward(x.contiguous())
                # Store BF16 only after checking that conversion is lossless.
                bits = y.bfloat16()
                assert torch.equal(bits.float(), y)
                self.raw[j:j+batch, t].copy_(bits, non_blocking=True)
            assert model.position == 512
        torch.xpu.synchronize()

    def allocate(self, batch, size):
        assert batch == 1 and size == 512 and self.window == 0

    def reset(self):
        assert 0 <= self.window < 16

    def forward(self, ids, *, all_logits):
        j = self.window
        assert all_logits and torch.equal(ids[0], self.prompts[j])
        self.window += 1
        return self.raw[j:j+1].to(ids.device).float()


@torch.inference_mode()
def main(a):
    if not __debug__ or os.fstat(9).st_ino != os.stat("/tmp/b70-mxfp4-gpu.lock").st_ino:
        raise RuntimeError("run via the shared M5 runner")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(4)
    seed = secrets.randbits(31)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(str(a.path), local_files_only=True)
    tokens = tok.encode(a.corpus.read_text(), add_special_tokens=False)
    model = SpeedModel(a.path)
    inputs = torch.tensor(tokens[:8193], dtype=torch.long, device=model.device)
    out = dict(seed=seed, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               device=torch.xpu.get_device_name(0), baseline=False, mode="batches")
    for batch in (8, 16):
        target = BatchTeacher(model, inputs, batch)
        out[str(batch)] = gate.quality(a, tok, target)
        assert target.window == 16
        del target
    out.update(complete=True, passed=all(out[k]["passed"] for k in ("8", "16")))
    gate.m4.write(a.output, out)
    assert out["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--logits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(mode="batches", reference=gate.REFERENCE, corpus=Path("models/m4-corpus/test.txt"))
    with torch.xpu.stream(torch.xpu.Stream()):
        main(p.parse_args())

"""Count MXFP8 expansion predicates on all layers or measure the first 16.

From the project root with the B70 lock held, run
    python -m scripts.isa_mxfp8 count
    python -m scripts.isa_mxfp8 measure --seed N
Repeat measure with the same seed on both builds. Hashes cover all 16 layers.
"""
import argparse
import hashlib
import json
import secrets
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from mxfp4_infer.loader import Loader
from mxfp4_infer.mxfp8 import _mxfp8, repack_mxfp8


def keys(layer, projection):
    return [f"model.layers.{layer}.self_attn.{ch}_proj" for ch in projection]


def data(src, names):
    return tuple(torch.cat([src._cpu(name + suffix).view(torch.uint8) for name in names])
                 for suffix in (".weight", ".weight_scale"))


def count(src, projection):
    # Within each 16-byte expansion the offline permutation is immaterial.
    # Rows are contiguous groups of 16. Each lane contributes one row, and
    # two expansions cover one 32-wide scale group.
    layers = []
    for i in range(src.config["num_hidden_layers"]):
        raw, _ = data(src, keys(i, projection))
        n, k = raw.shape
        mag = (raw.numpy() & 127).reshape(n // 16, 16, k // 16, 16)
        zero = mag == 0
        sub = (mag < 8) & ~zero
        z = zero.any(axis=(1, 3))
        s = sub.any(axis=(1, 3))
        # Replay the old all_of_group predicate. 127 + 0x78 is below 256,
        # so packed dword addition cannot carry across these bytes.
        fast = (((mag + 0x78) & 0x80) == 0x80).all(axis=(1, 3))
        if not np.array_equal(~fast, z | s):
            raise AssertionError("subgroup predicate mismatch")
        layers.append(dict(weights=raw.numel(), zeros=int(zero.sum()),
                           negative_zeros=int((raw.numpy() == 128).sum()), subnormals=int(sub.sum()),
                           groups=z.size, misses=int((~fast).sum()), zero_only=int((z & ~s).sum()),
                           sub_only=int((s & ~z).sum()), both=int((z & s).sum())))
    total = {key: sum(item[key] for item in layers) for key in layers[0]}
    return dict(total=total, layers=layers)


def timings(launch):
    launch()
    torch.xpu.synchronize()
    times = []
    for _ in range(7):
        start = time.perf_counter_ns()
        launch()
        torch.xpu.synchronize()
        times.append((time.perf_counter_ns() - start) / 16_000)
    return round(statistics.median(times), 4)


def measure(src, projection):
    names = [keys(i, projection) for i in range(16)]
    packed = [repack_mxfp8(w.view(torch.float8_e4m3fn), s)
              for w, s in (data(src, group) for group in names)]
    plain = [torch.cat([src.weight(name) for name in group]) for group in names]
    n, k = plain[0].shape
    q = torch.xpu.current_stream().sycl_queue
    result = {}
    for m in (1, 4, 8, 9, 16, 128, 512):
        x = torch.randn(m, k, device="xpu", dtype=torch.bfloat16)
        y = torch.empty(m, n, device="xpu", dtype=torch.bfloat16)
        args = [(q, x.data_ptr(), w.data_ptr(), s.data_ptr(), y.data_ptr(), m, n, k)
                for w, s in packed]

        def native():
            for arg in args:
                _mxfp8.run(*arg)

        def expanded():
            for w in plain:
                torch.nn.functional.linear(x, w)

        us = timings(native)
        bf = timings(expanded)
        digest = hashlib.sha256()
        for arg in args:
            _mxfp8.run(*arg)
            digest.update(y.view(torch.uint8).cpu().numpy())
        result[m] = dict(mx_us=us, bf16_us=bf, sha256=digest.hexdigest())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["count", "measure"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    src = Loader(Path("models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"))
    if args.mode == "count":
        report = {kind: count(src, kind) for kind in ("qkv", "o")}
    else:
        seed = args.seed if args.seed is not None else secrets.randbits(31)
        torch.manual_seed(seed)
        report = {"seed": seed, **{kind: measure(src, kind) for kind in ("qkv", "o")}}
    print(json.dumps(report, indent=2))

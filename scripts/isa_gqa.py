"""Compare separately built Xe2 GQA functions in rotating order on one XPU stream.

Supply the original _native.so first, followed by test shared objects. Build
standalone gqa.cpp variants with the same device flags as build_native.sh.
Give both kernel classes unique names in every variant, including the
finalizer, to prevent collisions in the SYCL program registry.
The first argument supplies the bitwise reference. Each timing streams 48
different KV buffers, sharing one scratch allocation as in the model.
"""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import secrets
from statistics import median
import subprocess
import time

import torch


def load(path):
    syms = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
    name, = [s.split()[-1] for s in syms.splitlines() if "m5_gqa" in s]
    fn = getattr(ct.CDLL(str(path.resolve())), name)
    fn.argtypes = [ct.c_size_t] * 6 + [ct.c_int] * 4
    fn.restype = None
    return fn


def run(paths, trace, seed):
    torch.manual_seed(seed)
    stream = torch.xpu.current_stream().sycl_queue
    fns = [load(p) for p in paths]
    if trace:
        tracer = ct.CDLL("build/spills.so")
    print(json.dumps(dict(seed=seed, device=torch.xpu.get_device_name(),
                          libs={p.name: sha256(p.read_bytes()).hexdigest() for p in paths})))
    for b, seq in [(1, 1), (8, 1), (16, 1), (1, 5), (1, 9)]:
        for pos in (128, 512, 2048):
            cap = pos + seq + 13
            q = torch.randn(48, b, 32, seq, 128, device="xpu", dtype=torch.bfloat16)
            kv = torch.randn(48, 2, b, 4, cap, 128, device="xpu", dtype=q.dtype)
            kv[..., pos+seq:, :] = float("nan")
            partial = torch.empty(b*seq, 32, 16, 130, device="xpu", dtype=torch.float32)
            out = torch.empty_like(q)
            args = [(stream, x.data_ptr(), k.data_ptr(), v.data_ptr(), y.data_ptr(),
                     partial.data_ptr(), b, seq, pos, cap)
                    for x, (k, v), y in zip(q, kv, out)]
            for i, fn in enumerate(fns):
                if trace:
                    torch.xpu.synchronize()
                    assert tracer.start() == 0
                for a in args[:1] if trace else args:
                    fn(*a)
                torch.xpu.synchronize()
                if trace:
                    assert tracer.stop() == 0
                bits = out[:1] if trace else out
                assert torch.isfinite(bits).all()
                if not i:
                    reference = bits.view(torch.int16).clone()
                else:
                    assert torch.equal(bits.view(torch.int16), reference), (b, seq, pos, paths[i])
            samples = [[] for _ in fns]
            if not trace:
                for rep in range(-2, 4 * len(fns)):
                    for index in range(len(fns)):
                        i = (index + rep) % len(fns)
                        fn = fns[i]
                        start = time.perf_counter_ns()
                        for a in args:
                            fn(*a)
                        torch.xpu.synchronize()
                        dt = time.perf_counter_ns() - start
                        if rep >= 0:
                            samples[i].append(dt)
            row = dict(batch=b, seq=seq, prefix=pos, identical=True, ns_48=samples,
                       us=[round(median(s)/48000, 3) for s in samples if s])
            print(json.dumps(row), flush=True)
            del kv, q, out, args, partial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", type=Path, nargs="+")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    with torch.inference_mode(), torch.xpu.stream(torch.xpu.Stream()):
        run(args.libraries, args.trace, secrets.randbits(31))

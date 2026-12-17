"""Supplementary CPU and Level Zero probes, excluded from ranking and latency."""
import argparse
from bisect import bisect_right
from collections import Counter
import cProfile
import ctypes
import json
import os
from pathlib import Path
import pstats
import re
import tempfile
import time

import torch
from transformers import AutoTokenizer
from verifier.m3_timing import prompts
from mxfp4_infer import Model


def trace(model, ids):
    lib = ctypes.CDLL(str(Path("build/m2b_trace.so").resolve()))
    lib.start.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    streams = [layer.engine for layer in model.layers if layer.engine is not None]
    banks = sorted((engine.host.data_ptr(), j) for j, engine in enumerate(streams))
    bases = [base for base, _ in banks]
    torch.xpu.synchronize()
    with tempfile.TemporaryFile() as f:
        prev = os.dup(2)
        try:
            os.dup2(f.fileno(), 2)
            # Label the whole address range and classify actual sources below.
            if lib.start(0, ctypes.c_size_t(-1)):
                raise RuntimeError("cannot start tracer")
            try:
                y = model.forward(ids)
                torch.xpu.synchronize()
            finally:
                if lib.stop():
                    raise RuntimeError("cannot stop tracer")
        finally:
            os.dup2(prev, 2)
            os.close(prev)
        f.seek(0)
        log = f.read().decode()
    assert torch.isfinite(y).all()
    kernels = re.findall(r'^ZE_METADATA spill=(\d+).*? name=(.*)$', log, re.M)
    assert kernels and len(kernels) == log.count("ZE_METADATA")
    copies = re.findall(r'^ZE_COPY bytes=(\d+) weight=\d+ offset=(\d+)', log, re.M)
    assert len(copies) == log.count("ZE_COPY")
    fetched = [Counter() for _ in streams]
    total = 0
    for size, address in copies:
        size, address = int(size), int(address)
        idx = bisect_right(bases, address)-1
        if idx < 0:
            continue
        base, j = banks[idx]
        host = streams[j].host
        if address-base >= host.nbytes:
            continue
        expert, offset = divmod(address-base, host.size(1))
        assert offset+size <= host.size(1)
        fetched[j][expert] += size
        total += size
    for engine, experts in zip(streams, fetched):
        assert len(experts) == engine.misses
        assert all(n == engine.host.size(1) for n in experts.values())
    spills = Counter((name, int(n)) for n, name in kernels if int(n))
    report = dict(kernels=len(kernels), max_spill=max(int(n) for n,_ in kernels),
                  spilled=[dict(kernel=k, bytes=b, count=c) for (k,b),c in spills.items()],
                  copy_commands=len(copies), payload_bytes=total,
                  fetched_per_layer=list(map(len, fetched)))
    return y.argmax(-1, keepdim=True), report


@torch.inference_mode()
def main(args):
    tok = AutoTokenizer.from_pretrained(args.path, local_files_only=True)
    model = Model(args.path, offload=args.offload)
    results = []
    for b, size in ((1, 128), (8, 128), (1, 512), (1, 2048)):
        model.allocate(b, size + 16)
        ids = prompts(tok, b, size, 89).to("xpu")
        token, initial = trace(model, ids)
        token, step = trace(model, token)
        # Exclusive CPU thread time attributed to Python frames and native
        # built-ins by cProfile. Profiling itself affects execution.
        prof = cProfile.Profile(timer=time.thread_time)
        torch.xpu.synchronize()
        prof.enable()
        for _ in range(8):
            token = model.forward(token).argmax(-1, keepdim=True)
        prof.disable()
        torch.xpu.synchronize()
        stats = pstats.Stats(prof)
        groups = Counter()
        for (path, _, _), (_, _, own, _, _) in stats.stats.items():
            group = ("native" if path == "~" else "runner_python" if
                     "/mxfp4_" in path else "other_python")
            groups[group] += own*1e3/8
        results.append(dict(batch=b, prompt_tokens=size, prefill=initial, decode=step, profiled_thread_ms=dict(groups)))
        print(b, size, initial["max_spill"], step["max_spill"], step["payload_bytes"], groups, flush=True)
    args.output.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

"""Isolate Qwen3's native BF16 vocabulary projection on an idle B70.

Invoke via python -m scripts.isa_head under the shared GPU lock. Run in a
separate process for each extension. Reuse the seed to compare output digests.
"""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import secrets
from statistics import median
from time import perf_counter_ns

import torch
from safetensors import safe_open

from mxfp4_infer import _native
from mxfp4_infer.native import H, V, pack_head


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", type=int, default=secrets.randbits(31))
    parser.add_argument("--trace", action="store_true", help="untimed, requires ZE_ENABLE_TRACING_LAYER=1")
    args = parser.parse_args()

    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    shard = args.model / index["weight_map"]["lm_head.weight"]
    with safe_open(str(shard), framework="pt") as tensors:
        packed = pack_head(tensors.get_tensor("lm_head.weight").to("xpu"))
    x = torch.randn(16, H, generator=torch.Generator().manual_seed(args.seed),
                    dtype=torch.bfloat16).to("xpu")
    y = x.new_empty((16, V))
    ptrs = torch.xpu.current_stream().sycl_queue, x.data_ptr(), packed.data_ptr(), y.data_ptr()
    if args.trace:
        torch.xpu.synchronize()
        tracer = ctypes.CDLL("build/m2b_trace.so")
        if tracer.start(0, 0):
            raise RuntimeError("tracer start failed")
        for n in (1, 8, 16):
            _native.head(*ptrs, n)
        torch.xpu.synchronize()
        if tracer.stop():
            raise RuntimeError("tracer stop failed")
        return

    data = dict(seed=args.seed, bytes=packed.nbytes,
                binary=sha256(Path(_native.__file__).read_bytes()).hexdigest(), rows={})
    flush = torch.empty(64 * 1024**2, dtype=torch.uint8, device="xpu")
    _native.head(*ptrs, 16)
    reference = y.clone()
    for n in (1, 8, 16):
        y.zero_()
        _native.head(*ptrs, n)
        torch.testing.assert_close(y[:n].view(torch.int16), reference[:n].view(torch.int16),
                                   atol=0, rtol=0)
        samples = []
        for i in range(8 + 31):
            flush.fill_(i)
            torch.xpu.synchronize()
            start = perf_counter_ns()
            _native.head(*ptrs, n)
            torch.xpu.synchronize()
            samples.append(perf_counter_ns() - start)
        ns = samples[8:]
        data["rows"][n] = dict(
            sha256=sha256(y[:n].cpu().view(torch.int16).numpy().tobytes()).hexdigest(),
            median_ns=median(ns), GB_s=round(packed.nbytes / median(ns), 2), ns=ns)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()

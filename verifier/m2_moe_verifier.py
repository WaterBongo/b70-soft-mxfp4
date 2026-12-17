"""Locked M2-A gates. Run from main via scripts/run_m2.sh on an idle B70."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.mxfp4_verifier import (L2_FLUSH_BYTES, bench_gemm, dequant_mxfp4_fp32)
from verifier.m2_baselines import dense
import mxfp4_xpu as mx

GEOMETRIES = {"small": (64, 2048, 512), "large": (256, 4096, 1536)}
REGIMES = [("decode", 1), ("decode", 8), ("spec", 4), ("spec", 8),
           ("spec", 16), ("prefill", 256), ("prefill", 1024)]
DEVICE = torch.device("xpu", 0)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
VENDORS = ("onemkl_bf16", "torch_bf16")


def check(y, expected, label):
    torch.xpu.synchronize()
    assert y.device == DEVICE and y.shape == expected.shape, label
    assert y.dtype == expected.dtype and y.is_contiguous(), label
    assert torch.isfinite(y).all() and torch.isfinite(expected).all(), label
    rel = ((y.float() - expected.float()).norm() / (expected.float().norm() + 1e-12)).item()
    torch.testing.assert_close(y, expected, rtol=0.02, atol=0.02, msg=lambda s: label + "\n" + s)
    assert rel <= 0.001, (label, rel)
    return rel


def routing(e, b, regime, seed):
    rng = random.Random(seed)
    if regime == "edges":
        counts = [0, 1, 0, 3, 7, 0, 17, 33] + [0] * (e - 8)
        ids = [i for i, c in enumerate(counts) for _ in range(c)]
        rng.shuffle(ids)
        return torch.tensor(ids).view(-1, 1)
    if regime == "single":
        return torch.full((b, 1), e - 1, dtype=torch.long)
    # Sample without replacement. Permute the hot experts for each seed.
    perm = list(range(e))
    rng.shuffle(perm)
    shared = perm[:6] if regime == "spec" else []
    tail = perm[len(shared):]
    skew = 0.92 if regime == "prefill" else 0.60
    weights = [(j + 1) ** -skew for j in range(len(tail))]
    ids = []
    for _ in range(b):
        selected = shared.copy()
        while len(selected) < 8:
            v = rng.choices(tail, weights=weights)[0]
            if v not in selected:
                selected.append(v)
        rng.shuffle(selected)
        ids.append(selected)
    return torch.tensor(ids)


def make_weights(e, h, i, seed, vendor=False, zero=False):
    # Same source bytes for every variant. Chunk packing to bound peak memory.
    result = []
    for stage, (n, k) in enumerate(((2*i, h), (h, i))):
        torch.manual_seed(seed + stage)
        q = torch.randint(256, (e, n, k//2), device=DEVICE, dtype=torch.uint8)
        s = torch.randint(116, 121, (e, n, k//32), device=DEVICE, dtype=torch.uint8)
        if zero:
            q.fill_(0x88)
        if vendor:
            p = torch.empty((e, n, k), device=DEVICE, dtype=torch.bfloat16)
        else:
            p = mx.Packed(torch.empty((e*n//16, k//32, 16, 16), device=DEVICE, dtype=torch.uint8),
                          torch.empty((e*n//16, k//32, 16), device=DEVICE, dtype=torch.uint8))
        for j in range(0, e, 4):
            raw = q[j:j+4].flatten(0, 1), s[j:j+4].flatten(0, 1)
            if vendor:
                p[j:j+4].flatten(0, 1).copy_(dequant_mxfp4_fp32(*raw))
            else:
                part = mx.repack_mxfp4(*raw)
                for dst, src in zip(p, part):
                    dst[j*n//16:(j+4)*n//16].copy_(src)
        result.append((q, s, p))
    return result


def activation(gate_up, dtype):
    gate, up = gate_up.float().chunk(2, dim=1)
    return (F.silu(gate) * up).to(dtype)


def oracle(x, weights, counts, vendor=False):
    # Reconstruct directly from original bytes in bounded expert chunks.
    # The dense vendor baseline rounds both GEMM destinations to BF16.
    offset = 0
    gates, mids, downs = [], [], []
    for j, c in enumerate(counts):
        if not c:
            continue
        a = x.narrow(0, offset, c)
        offset += c
        q, s, _ = weights[0]
        g = a.float() @ dequant_mxfp4_fp32(q[j], s[j]).T
        gates.append(g)
        z = activation(g.bfloat16() if vendor else g, x.dtype)
        mids.append(z)
        q, s, _ = weights[1]
        d = z.float() @ dequant_mxfp4_fp32(q[j], s[j]).T
        downs.append(d.bfloat16() if vendor else d)
    return torch.cat(gates), torch.cat(mids), torch.cat(downs)


def probe(label, fn, one=False):
    # Outside all timed regions. Read actual Level Zero metadata for this call.
    torch.xpu.synchronize()
    lib = ctypes.CDLL(str(ROOT / "build/spills.so"))
    with tempfile.TemporaryFile() as f:
        prev = os.dup(2)
        try:
            os.dup2(f.fileno(), 2)
            if lib.start():
                raise RuntimeError("Level Zero tracing unavailable")
            try:
                fn()
                torch.xpu.synchronize()
            finally:
                if lib.stop():
                    raise RuntimeError("Level Zero tracing failed")
        finally:
            os.dup2(prev, 2)
            os.close(prev)
        f.seek(0)
        raw = f.read().decode()
    values = [int(x) for x in re.findall(r"^ZE_METADATA spill=(\d+)", raw, re.M)]
    assert values and len(values) == raw.count("ZE_METADATA") and max(values) == 0, (label, raw[:512])
    assert not one or len(values) == 1, (label, len(values), raw[:512])
    print("probe", label, "launches", len(values), "max_spill", max(values),
          "metadata_sha256", hashlib.sha256(raw.encode()).hexdigest()[:16])
    if one:
        print(raw.strip())
    return len(values)


def measure(fn, flush):
    # Exactly M1's locked 8 warmups and 30 timed calls with both waits.
    return bench_gemm(fn, flush) * 1e6


def case(module, backend, geometry, dims, weights, kind, b, dt, seed, flush):
    e, h, i = dims
    vendor = backend in VENDORS
    dtype = DTYPES[dt]
    ids = routing(e, b, kind, seed)
    b, top = ids.shape
    rows = ids.numel()
    order = ids.flatten().argsort(stable=True)
    counts = tuple(ids.flatten().bincount(minlength=e).tolist())
    active = sum(c > 0 for c in counts)
    inverse = order.argsort().to(DEVICE)
    gather = (order // top).to(DEVICE)
    torch.manual_seed(seed + 1)
    x = torch.randn((b, h), dtype=dtype, device=DEVICE)
    coeff = torch.randn((b, top), device=DEVICE).softmax(1).unsqueeze(-1)
    sorted_x = torch.empty((rows, h), dtype=dtype, device=DEVICE)

    def gather_x():
        return torch.index_select(x, 0, gather, out=sorted_x)

    def combine(y):
        return (y.index_select(0, inverse).view(b, top, h).float() * coeff).sum(1)

    gather_x()
    ref_g, ref_z, ref_d = oracle(sorted_x, weights, counts, vendor)
    # Independent scatter in token order checks the final routed result.
    target = torch.zeros((b, h), device=DEVICE)
    target.index_add_(0, gather, ref_d.float() * coeff.view(-1, 1).index_select(0, order.to(DEVICE)))
    w1, w2 = (w[2] for w in weights)
    label = f"{backend}/{geometry}/{kind}{b}/{dt}"
    errors = []
    if vendor:
        layer = dense(backend, sorted_x, (w1, w2), counts)
    else:
        plan = module.prepare(counts, DEVICE)
        fused = module.FUSED
        def first():
            return plan.gate(sorted_x, w1) if fused else plan.linear(sorted_x, w1)

        def middle():
            g = first()
            return g if fused else activation(g, dtype)

        def layer():
            return plan.linear(middle(), w2)

        errors.append(check(first(), ref_z if fused else ref_g, label + "/projection"))
        errors.append(check(middle(), ref_z, label + "/swiglu"))
        errors.append(check(plan.linear(ref_z, w2), ref_d, label + "/down"))
        probe(label + "/gate_up", first, True)
        probe(label + "/down", lambda: plan.linear(ref_z, w2), True)

    def routed():
        gather_x()
        return combine(layer())

    errors.append(check(layer(), ref_d, label + "/all rows"))
    errors.append(check(routed(), target, label + "/routed"))
    # Detect stale output caching or address-only reuse with new activations.
    x.neg_()
    _, _, fresh = oracle(gather_x(), weights, counts, vendor)
    errors.append(check(routed(), combine(fresh), label + "/reuse"))
    x.neg_()
    gather_x()
    calls = probe(label + "/layer", routed)
    print("OK", label, "active", active, "rows", rows, "max_rel_l2", max(errors))
    info = dict(geometry=geometry, kind=kind, b=b, dt=dt, active=active, counts=counts,
                rows=rows, top=top, launches=calls, max_rel=max(errors), spill=0,
                unique_bytes=active*3*i*h*17//32)
    if kind == "spec" and not vendor:
        # Execute each draft token separately, with the identical projection,
        # down, gather and combine code and no inter-token weight sharing.
        pieces = []
        for t, row in enumerate(ids):
            plan_t = module.prepare(tuple(row.bincount(minlength=e).tolist()), DEVICE)
            token = torch.full((top,), t, device=DEVICE, dtype=torch.long)
            inv_t = row.argsort().argsort().to(DEVICE)
            pieces.append((plan_t, token, inv_t, coeff[t]))
        def naive():
            outputs = []
            for pl, token, inv, coef in pieces:
                a = x.index_select(0, token)
                z = pl.gate(a, w1) if fused else activation(pl.linear(a, w1), dtype)
                d = pl.linear(z, w2)
                outputs.append((d.index_select(0, inv) * coef).sum(0))
            return torch.stack(outputs)
        errors.append(check(naive(), target, label + "/naive"))
        probe(label + "/naive", naive)
        info["max_rel"] = max(errors)
        if flush is not None:
            info["naive_us"] = measure(naive, flush)
    if flush is not None:
        info["us"] = measure(routed, flush)
        if not vendor:
            info["proj_us"] = measure(first, flush)
            info["proj_bw"] = (active*2*i*h*17//32) / info["proj_us"] / 1e3
            info["bw"] = info["unique_bytes"] / info["us"] / 1e3
        print("median_us", label, info["us"], "unique_GB/s", info.get("bw"))
    return info


@torch.no_grad()
def main(args):
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    random.seed(args.seed)
    vendor = args.backend in VENDORS
    module = None
    if not vendor:
        sys.path.insert(0, str(args.tree.resolve()))
        import mxfp4_moe as module
        assert Path(module.__file__).resolve().parents[1] == args.tree.resolve()
        assert module.FUSED == (args.backend == "moe-fused-swiglu")
    dtypes = ["bf16"] if vendor else ["bf16", "fp16"]
    print("Device", torch.xpu.get_device_name(), "seed", args.seed, "backend", args.backend)
    flush = None
    if not args.audit:
        flush = torch.empty(L2_FLUSH_BYTES, device=DEVICE, dtype=torch.uint8)
    results = []
    with torch.xpu.stream(torch.xpu.Stream()):
        for idx, kind in enumerate(("edges", "single", "zero")):
            dims = (10, 320, 160)
            weights = make_weights(*dims, args.seed + idx*2, vendor, zero=kind == "zero")
            for dt in dtypes:
                case(module, args.backend, "edge", dims, weights, kind, 19, dt,
                     args.seed + idx, None)
            del weights
        for idx, (geometry, dims) in enumerate(GEOMETRIES.items()):
            torch.xpu.empty_cache()
            weights = make_weights(*dims, args.seed + 10 + 2*idx, vendor)
            for j, (kind, b) in enumerate(REGIMES):
                for dt in dtypes:
                    info = case(module, args.backend, geometry, dims, weights, kind, b,
                                dt, args.seed + idx*100 + j, flush)
                    results.append(info)
            del weights
    torch.xpu.synchronize()
    assert len(results) == len(dtypes)*14
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print("PASS", args.backend, len(results), "full cases")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backend", choices=[*VENDORS, "moe-tilemap", "moe-persistent",
                                         "moe-fused-swiglu", "moe-bucketed"])
    cli.add_argument("tree", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=20261217)
    cli.add_argument("--audit", action="store_true")
    main(cli.parse_args())

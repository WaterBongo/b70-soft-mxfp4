"""Locked M2-B replay. Every timed output is checked against the M2 FP32 oracle."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier import m2_moe_verifier as v
from mxfp4_moe.routed import Route, Experts

RESIDENT = ("route-host", "route-device", "route-direct")
OFFLOAD = ("offload-serial", "offload-double", "offload-lru", "offload-hot")
SLOTS, CHUNK = 16, 4
WARM, REPEAT = 8, 30
REGIMES = (("hot", 1), ("cold", 1), ("mixed", 1), ("shift", 1),
           ("decode", 8), ("spec", 8), ("prefill", 256))
DEVICE = v.DEVICE


def trace(fn, host, label):
    lib = ctypes.CDLL(str(ROOT / "build/m2b_trace.so"))
    lib.start.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    torch.xpu.synchronize()
    with tempfile.TemporaryFile() as f:
        prev = os.dup(2)
        try:
            os.dup2(f.fileno(), 2)
            if lib.start(host.data_ptr() if host is not None else 0,
                         host.nbytes if host is not None else 0):
                raise RuntimeError("tracer unavailable")
            try:
                y = fn()
                torch.xpu.synchronize()
            finally:
                if lib.stop():
                    raise RuntimeError("tracer failed")
        finally:
            os.dup2(prev, 2)
            os.close(prev)
        f.seek(0)
        log = f.read().decode()
    spills = [int(x) for x in re.findall(r"^ZE_METADATA spill=(\d+)", log, re.M)]
    copies = [tuple(map(int, row)) for row in re.findall(
        r"^ZE_COPY bytes=(\d+) weight=(\d+) offset=(\d+)", log, re.M)]
    assert spills and not max(spills) and len(spills) == log.count("ZE_METADATA"), (label, log[:512])
    transfers = {}
    if host is not None:
        stride = host.shape[1]
        for size, weight, offset in copies:
            if weight:
                assert offset + size <= host.nbytes
                while size:
                    expert, off = divmod(offset, stride)
                    length = min(stride - off, size)
                    transfers[expert] = transfers.get(expert, 0) + length
                    size -= length
                    offset += length
            else:
                assert size < stride, (label, "unexpected non-bank transfer", size)
        assert all(size == stride for size in transfers.values()), transfers
    print("probe", label, "kernels", len(spills), "spill=0", "copies", len(copies),
          "host_experts", sorted(transfers), flush=True)
    return y, transfers, len(copies), len(spills)


def make_bank(raw, dims):
    e, h, i = dims
    p, d = [w[2] for w in raw]
    bank = Experts(e, h, i, p, d)
    host = torch.empty((e, 3*h*i*17//32), device="cpu", dtype=torch.uint8, pin_memory=True)
    assert host.is_pinned()
    offset = 0
    for buf in (*p, *d):
        piece = buf.view(e, -1)
        host[:, offset:offset + piece.shape[1]].copy_(piece)
        offset += piece.shape[1]
    assert offset == host.shape[1]
    return bank, host


def route_ids(e, batch, kind, step, seed):
    gen = random.Random(seed)
    slots = list(range(e))
    gen.shuffle(slots)
    gen = random.Random(seed * 53 + step)
    if kind == "hot":
        ids = gen.sample(slots[:12], 8)
    elif kind == "cold":
        ids = [slots[(8*step+j) % e] for j in range(8)]
        gen.shuffle(ids)
    elif kind == "mixed":
        ids = gen.sample(slots[:8], 6) + [slots[8+(2*step+j) % (e-8)] for j in range(2)]
        gen.shuffle(ids)
    elif kind == "shift":
        start = 12 * ((step // 10) % (e // 12))
        ids = gen.sample(slots[start:start+12], 8)
    elif kind == "repeat":
        return torch.full((batch, 8), e-1, dtype=torch.long)
    else:
        return v.routing(e, batch, kind, seed + step)
    return torch.tensor([ids], dtype=torch.long)


def inputs(dims, kind, batch, dt, count, seed):
    e, h, i = dims
    torch.manual_seed(seed)
    cpu = torch.stack([route_ids(e, batch, kind, j, seed) for j in range(count)])
    x = torch.randn((count, batch, h), dtype=v.DTYPES[dt], device=DEVICE)
    c = torch.randn(cpu.shape, device=DEVICE).softmax(-1)
    return cpu, x, c


def reference(raw, cpu, x, c):
    # Sort all replay assignments once for an independent FP32 result. No
    # candidate layout or arithmetic is used to form the reference.
    count, b, top = cpu.shape
    h = x.shape[-1]
    order = cpu.flatten().argsort(stable=True)
    ix = (order // top).to(DEVICE)
    counts = tuple(cpu.flatten().bincount(minlength=len(raw[0][0])).tolist())
    a = x.view(-1, h).index_select(0, ix)
    _, _, out = v.oracle(a, raw, counts)
    target = torch.zeros((count*b, h), device=DEVICE)
    target.index_add_(0, ix, out * c.view(-1, 1).index_select(0, order.to(DEVICE)))
    return target.view(count, b, h)


def overlap(events):
    # Events share a device clock. Measure the intersection of copy and compute
    # envelopes separately from latency. This is diagnostic, never a time rebate.
    if not events:
        return None
    origin = events[0][1]
    spans = [(name, origin.elapsed_time(start)*1000, origin.elapsed_time(end)*1000)
             for name, start, end in events]
    assert all(b >= a for _, a, b in spans)
    def total(name):
        return sum(b-a for n, a, b in spans if n == name)
    shared = sum(max(0., min(b, d)-max(a, c))
                 for n, a, b in spans if n == "copy"
                 for m, c, d in spans if m == "compute")
    return dict(copy_us=total("copy"), compute_us=total("compute"), intersection_us=shared,
                stages=len(spans), spans=spans)


def case(args, mod, raw, bank, host, geom, dims, kind, batch, dt, seed, flush):
    resident = args.name in RESIDENT
    e, h, inter = dims
    count = 5 if args.audit or geom == "edge" else WARM+REPEAT
    cpu, x, coeff = inputs(dims, kind, batch, dt, count, seed)
    target = reference(raw, cpu, x, coeff)
    ids = cpu.to(DEVICE)
    live = torch.empty_like(ids[0])
    label = f"{args.name}/{geom}/{kind}{batch}/{dt}"
    engine = None
    if not resident:
        begin = torch.xpu.memory_allocated()
        engine = mod.Engine(host, h, inter, cache_slots=SLOTS, chunk=CHUNK)
        delta = torch.xpu.memory_allocated() - begin
        # Bound the weight arena to persistent slots + two staging windows.
        assert 0 < delta <= (SLOTS+2*CHUNK)*host.shape[1] + (1<<20), (label, delta)
    def call(j):
        if args.name == "route-host":
            return Route(live, e, DEVICE)(x[j], bank, coeff[j])
        if resident:
            return mod.resident(x[j], live, coeff[j], bank)
        return engine(x[j], live, coeff[j])

    times, errors, traffic, active, probes = [], [], [], [], []
    previous = None
    for j in range(count):
        live.copy_(ids[j])
        unique = set(cpu[j].flatten().tolist())
        # First two changing-ID calls and one steady-state trace. Untimed
        # probes advance the *same* replay once, never warming a timed call.
        testing = j < 2 or j == min(WARM-1, count-1)
        if testing:
            if engine is not None:
                engine.profile = True
                engine.events = []
            y, fetched, ncopy, kernels = trace(lambda: call(j), None if resident else host, label)
            if args.name in ("route-direct", "route-device"):
                assert ncopy == 0, (label, "resident ID path touched host or issued a copy", ncopy)
            if engine is not None:
                assert set(fetched) <= unique, (label, fetched, unique)
                assert len(fetched) == engine.misses, (label, len(fetched), engine.misses)
                if j == 0:
                    assert set(fetched) == unique, "unreported cache preload"
                engine.profile = False
            probes.append(dict(j=j, copies=ncopy, kernels=kernels, spill=0,
                               payload=sum(fetched.values()),
                               timing=overlap(engine.events) if engine is not None else None))
        elif not args.audit and geom != "edge" and j >= WARM:
            flush.zero_()
            torch.xpu.synchronize()
            t0 = time.perf_counter_ns()
            y = call(j)
            torch.xpu.synchronize()
            times.append((time.perf_counter_ns()-t0) / 1000)
            traffic.append(0 if resident else int(engine.misses)*host.shape[1])
            active.append(len(unique))
        else:
            y = call(j)
        if not resident:
            assert 0 <= engine.misses <= len(unique)
            if args.name in ("offload-serial", "offload-double"):
                assert engine.misses == len(unique)
        errors.append(v.check(y, target[j], label + "/" + str(j)))
        if previous is not None:
            old, snapshot = previous
            assert old.data_ptr() != y.data_ptr()
            torch.testing.assert_close(old, snapshot, rtol=0, atol=0)
        previous = y, y.clone()

    # A final replay checks the actual warmed state, including replacement pressure.
    if engine is not None:
        j = count - 1
        engine.profile = True
        engine.events = []
        y, fetched, nc, nk = trace(lambda: call(j), host, label + "/warm")
        assert set(fetched) <= unique and len(fetched) == engine.misses
        if args.name in ("offload-lru", "offload-hot") and kind == "hot" and count > WARM:
            assert not fetched, "a fully warmed 12-expert pool must fit in 16 cache slots"
        errors.append(v.check(y, target[j], label + "/warm"))
        probes.append(dict(j="warm", copies=nc, kernels=nk, spill=0,
                           payload=sum(fetched.values()), timing=overlap(engine.events)))
        engine.profile = False
    # Exercise event dependencies without an intervening device wait.
    if geom == "edge":
        outputs = []
        for j in range(count):
            live.copy_(ids[j])
            outputs.append(call(j))
        for j, y in enumerate(outputs):
            errors.append(v.check(y, target[j], label + "/inflight"))
        if engine is not None:
            # Caller must be able to invalidate all hot slots after a model update.
            first = host.clone()
            try:
                host.zero_()
                engine.invalidate()
                check_zero = call(count - 1)
                torch.xpu.synchronize()
                assert torch.isfinite(check_zero).all() and check_zero.abs().max().item() == 0
            finally:
                host.copy_(first)
                engine.invalidate()
            errors.append(v.check(call(count - 1), target[-1], label + "/invalidate"))
    info = dict(geometry=geom, regime=kind, batch=batch, dt=dt, seed=seed, probes=probes,
                max_rel=max(errors), checked=len(errors), spill=0)
    if times:
        assert len(times) == REPEAT
        info.update(us=sorted(times)[REPEAT//2], p95_us=sorted(times)[28],
                    samples_us=times, payload_bytes=traffic, unique=active,
                    avg_mib=sum(traffic)/REPEAT/2**20,
                    hit_rate=1-sum(traffic)/host.shape[1]/sum(active))
    print("PASS", label, "rel_l2", max(errors), "us", info.get("us"), flush=True)
    return info


@torch.no_grad()
def main(args):
    if not __debug__:
        raise RuntimeError("gate assertions required")
    mod = None
    if args.name != "route-host":
        sys.path.insert(0, str(args.tree.resolve()))
        if args.name in RESIDENT:
            import mxfp4_dynamic as mod
        else:
            import mxfp4_offload as mod
        assert Path(mod.__file__).resolve().parents[1] == args.tree.resolve()
    print(torch.xpu.get_device_name(), args.name, "seed", args.seed, "audit", args.audit)
    rows = []
    with torch.xpu.stream(torch.xpu.Stream()):
        flush = torch.empty(v.L2_FLUSH_BYTES, device=DEVICE, dtype=torch.uint8)
        shapes = [("edge", (64, 320, 160)), *v.GEOMETRIES.items()]
        for gi, (geom, dims) in enumerate(shapes):
            torch.xpu.empty_cache()
            raw = v.make_weights(*dims, args.seed+2*gi)
            bank, host = make_bank(raw, dims)
            # The offload implementation is given only pinned bytes and dimensions.
            # Remove the GPU packed bank altogether for those runs.
            if args.name in OFFLOAD:
                del bank
                bank = None
                raw = [(q, s, None) for q, s, _ in raw]
            regimes = (("repeat", 17), ("shift", 1), ("prefill", 33),
                       ("decode", 8)) if geom == "edge" else REGIMES
            for ri, (kind, b) in enumerate(regimes):
                for dt in v.DTYPES:
                    seed = args.seed + gi*1000 + ri*100
                    rows.append(case(args, mod, raw, bank, host, geom, dims, kind, b, dt, seed, flush))
            del raw, bank, host
    torch.xpu.synchronize()
    assert len(rows) == 36
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print("PASS all", args.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RESIDENT + OFFLOAD)
    parser.add_argument("tree", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--audit", action="store_true")
    main(parser.parse_args())

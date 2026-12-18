"""M6 immutable numerical gates. Run in a fresh process via scripts/run_m6.sh."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
from contextlib import contextmanager

import numpy as np
import torch

from verifier.m6_fixture import write_fixture
from verifier.m6_reference import Reference

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/m6"
PROMPTS = {
    128: "c5325a222d44f6a17dd964b6ad0a93bebf8677738250baaec89fbdff67020c5c",
    512: "fe0dbd32ce09cbb7dfed478086dc9bfa6b8fd1e91e05d8100bd30b6f6520de7b",
    2048: "79a27d4b86f0e534b17a1f0a746c465d05867ced954e5acde11535ef56e1ca97",
}
GOLD = {
    128: "b097015971f6c3081d5e9b0817a703869b34ec06d83165b7709d14faacc44f91",
    512: "a5eda2b3d67d94737584bf40388003f7a635ae4eac153c40081b2551958b66d4",
    2048: "d7a8008dfeccb9a3418a3f0fffbac6ccd13fd395e817098b46c81a10d8ba8aaa",
}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def compare(ref, got):
    a, b = ref.detach().cpu().double(), got.detach().cpu().double()
    require(a.shape == b.shape and a.numel(), f"shape mismatch {a.shape} vs {b.shape}")
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), "non-finite output")
    cos = torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1)).mean().item()
    rel = ((b - a).norm() / a.norm().clamp_min(1.e-30)).item()
    return dict(cosine=cos, rel_l2=rel, passed=cos >= .999 and rel <= .01)


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@contextmanager
def traced(path):
    require(os.getenv("ZE_ENABLE_TRACING_LAYER") == "1", "tracer disabled")
    lib = ctypes.CDLL(str(BUILD / "trace.so"))
    require(ctypes.CDLL("libze_loader.so.1").zeInit(0) == 0, "zeInit")
    with path.open("xb") as f:
        saved = os.dup(2)
        try:
            os.dup2(f.fileno(), 2)
            require(lib.start(ctypes.c_void_p(0), ctypes.c_size_t(0)) == 0, "trace startup")
            try:
                yield
            finally:
                require(lib.stop() == 0, "trace shutdown")
                ctypes.CDLL(None).fflush(None)
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def audit(paths):
    entries = set()
    folder = Path((BUILD / 'dump_path').read_text().strip())
    for file in folder.rglob('*.zeinfo'):
        text = file.read_text()
        names = re.findall(r"^  - name:\s+(\S+)", text, re.M)
        regs = re.findall(r"grf_count:\s+(\d+)", text)
        require(len(names) == len(regs) and set(regs) == {"128"}, f"GRFs {file}: {regs}")
        entries.update(names)
    require(entries, "empty AOT inventory")
    seen, count = set(), 0
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.startswith("ZE_METADATA"):
                continue
            m = re.fullmatch(r"ZE_METADATA spill=0 private=\d+ local=\d+ simd=\d+ name=(\S+)", line)
            require(m, f"spilling or unknown kernel: {line}")
            seen.add(m[1])
            count += 1
    require(count and seen <= entries, f"unexpected runtime inventory {seen - entries}")
    return dict(launches=count, distinct=len(seen), compiled=len(entries), grf=128, spill=0,
                unseen=sorted(entries - seen), passed=seen == entries)


def mini(a, Engine):
    with tempfile.TemporaryDirectory(dir=BUILD) as root:
        ids = write_fixture(root, a.seed)
        oracle = Reference.load(Path(root))
        ref = oracle.forward(ids)
        append = oracle.forward(torch.cat([ids, ids[2:3]]))
        records, baseline = [], None
        passes = True
        for tier in (0, 1, 2):
            m = Engine(root, force=tier, max_prefill=32, capacity=64)
            before = m.stats()
            got = m.run(ids.tolist(), detail=True)
            step = m.run([int(ids[2])], start=len(ids), detail=True)
            counts = [x-y for x,y in zip(m.stats(), before)]
            require(counts[tier] > 0 and sum(counts[:3]) == counts[tier], f"tier bypass {counts}")
            require(counts[5] > 0 and (tier == 0 or counts[4] > 0)
                    and (tier != 2 or counts[3] > 0), f"missing physical transfers {counts}")
            require(len(got['layers']) == len(ref['layers']) == 5, "incomplete fixture")
            checks = [compare(x, y) for x,y in zip(ref['layers'], got['layers'])]
            checks.append(compare(ref['logits'], got['logits']))
            checks.append(compare(append['logits'][-1:], step['logits']))
            signature = [digest(t) for row in (got,step) for t in
                         [*row['layers'], *row['pre'], *row['routes'], row['logits']]]
            if baseline is None:
                baseline = signature
            require(baseline == signature, f"tier {tier} changed output bits")
            checks_pass = all(r['passed'] for r in checks)
            passes &= checks_pass
            records.append(dict(tier=tier, counters=counts, checks=checks,
                                fingerprint=signature[-1], passed=checks_pass))
            del m
        return dict(tiers=records, identical=True, seed=a.seed, passed=passes)


def prompt(a):
    raw = (a.baseline / f"prompts/{a.p}.i32").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROMPTS[a.p], "prompt changed")
    return np.frombuffer(raw, dtype='<i4').tolist()


def layers(a, Engine):
    ids = torch.tensor(prompt(a)[:8])
    ref = Reference.load(a.model)
    m = Engine(a.model, cpu_cold=a.hybrid)
    out = m.run(ids.tolist(), detail=True)
    records = {}
    for layer in (0,1,14,39):
        x, pre = out['inputs'][layer]
        y, next_pre, routes = ref.block(layer, ids, x, pre)
        chk = compare(y, out['layers'][layer])
        chk['pre'] = compare(next_pre, out['pre'][layer])
        chk['changed_routes'] = int((routes.sort(-1).values !=
                                      out['routes'][layer].sort(-1).values).sum())
        records[layer] = chk
    return dict(layers=records, passed=all(r['passed'] and r['pre']['passed']
                                          for r in records.values()))


def trajectory(a, Engine):
    ids = prompt(a)
    f, = (a.baseline / "runs").glob(f"p{a.p}-parity*-stock/logits.f32")
    raw = f.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == GOLD[a.p], "reference changed")
    ref = torch.from_numpy(np.frombuffer(raw, dtype='<f4').copy()).view(129,129280)
    expected = ref.argmax(1)
    require(expected.tolist() == np.fromfile(f.with_name('ids.i32'), dtype='<i4').tolist(),
            "saved token IDs disagree with logits")
    m = Engine(a.model, cpu_cold=a.hybrid)
    got = [m.run(ids)['logits'][-1]]
    for pos, t in enumerate(expected[:-1].tolist(), start=a.p):
        got.append(m.run([t], start=pos)['logits'][-1])
    rows = torch.stack(got)
    check = compare(ref, rows)
    check.update(ndiff=int((expected != rows.argmax(1)).sum()),
                 logit_bit_differences=int((ref.view(torch.int32) != rows.view(torch.int32)).sum()),
                 first=compare(ref[:1],rows[:1]), rows=len(got), p=a.p)
    return dict(teacher_forced=check, passed=check["passed"] and check["ndiff"] == 0)


def main():
    require(__debug__, "optimized interpreter")
    subprocess.run(["sha256sum","--quiet","-c","verifier/M6_VERIFIER.sha256"],cwd=ROOT,check=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mini","layers","trajectory","coverage"])
    ap.add_argument("--model", type=Path, default=Path.home()/"b70-mxfp4/models/DeepSeek-V4.1-Flash")
    ap.add_argument("--baseline",type=Path,default=Path.home()/"b70-integration/dsv41-real")
    ap.add_argument("--seed",type=int,default=secrets.randbits(31))
    ap.add_argument("--p",type=int,choices=list(PROMPTS),default=128)
    ap.add_argument("--hybrid",action="store_true")
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--traces",nargs="+",type=Path)
    a=ap.parse_args()
    require(not a.out.exists(),"use a fresh result file")
    if a.mode == "coverage":
        result = audit(a.traces)
    else:
        from mxfp4_infer.dsv41 import Engine
        log = Path(str(a.out)+".trace")
        print("mode",a.mode,"seed",a.seed,flush=True)
        with traced(log):
            result = {"mini":mini,"layers":layers,"trajectory":trajectory}[a.mode](a,Engine)
        result['trace'] = audit([log])
        # All launches must be spill-free. Require the union of all workloads
        # to cover every compiled entry in separate coverage mode.
    result.update(mode=a.mode, hybrid=a.hybrid)
    text = json.dumps(result,indent=2,allow_nan=False)
    a.out.write_text(text+"\n")
    print(text)
    require(result["passed"], "M6 gate failed")


if __name__ == "__main__":
    main()

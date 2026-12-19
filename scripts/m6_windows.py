"""Score four disjoint 128-target WikiText-2 windows. This is not a corpus PPL.

Run stock, m6 and score in that order with the same --out directory. Only
the first window has an independent CPU capture. Other windows are fixed by
the corpus length, regardless of any predictions. Only GPU modes take the lock.
"""

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
from pathlib import Path

from bench_m6 import BUILD, LOCK, ROOT, check_digests, cold, idle, save
from m6_ppl_stock import sha, verify_objects

WINDOWS = 4
CPU = "53c47dd77066b1d1b1e2b183e66bb7147dd501b54e5920973bc583c0c72937c7"
STOCK = "483fd17d04b0573dbe35f4ee481c70f137fc0ea1324dfb91f33f2034a2b4bd6c"


def windows(a):
    import torch
    from m6_ppl import ROWS, digest, inputs, require
    from tokenizers import Tokenizer

    prefix, targets = inputs(a)  # Includes corpus SHA-256 and pinned prefix checks.
    tokenizer = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    ids = tokenizer.encode(a.corpus.read_text(), add_special_tokens=False).ids
    offsets = [len(ids) * i // WINDOWS for i in range(WINDOWS)]
    require(len(ids) >= WINDOWS * ROWS, "overlapping windows")
    truth = torch.tensor([ids[i : i + ROWS] for i in offsets])
    prompts = torch.cat([prefix[:1].expand(WINDOWS, 1), truth[:, :-1]], dim=1).int()
    require(
        torch.equal(prompts[0], prefix) and torch.equal(truth[0], targets), "prefix"
    )
    return (
        prompts,
        truth,
        {
            "corpus": sha(a.corpus),
            "tokenizer": sha(a.model / "tokenizer.json"),
            "corpus_tokens_excluding_bos": len(ids),
            "target_offsets": offsets,
            "input_sha256": digest(prompts),
            "target_sha256": digest(truth.int()),
            "bos": int(prefix[0]),
        },
    )


def build_stock(a, folder):
    revision, _, objects, hashes = verify_objects(a.baseline)
    source = Path(__file__).with_name("m6_windows_stock.cc").resolve()
    exe = folder / "driver"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-I",
            a.baseline / "stock/src",
            source,
            *objects,
            "-lze_loader",
            "-pthread",
            "-o",
            exe,
        ],
        check=True,
    )
    return {
        "revision": revision,
        "objects": hashes,
        "source": sha(source),
        "driver": sha(exe),
    }


def stock_capture(a, folder, record, lock):
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "USER", "LOGNAME", "LANG")
        if k in os.environ
    }
    env.update(XE_L0_KERNEL_PROPS="1", LC_ALL="C")
    with (folder / "stdout").open("xb") as out, (folder / "stderr").open("xb") as err:
        subprocess.run(
            [
                folder / "driver",
                a.model,
                a.baseline / "stock/aot",
                folder / "inputs.i32",
                folder / "logits.f32",
            ],
            stdout=out,
            stderr=err,
            env=env,
            pass_fds=(lock.fileno(),),
            check=True,
        )
    logs = (folder / "stdout").read_text() + "\n" + (folder / "stderr").read_text()
    kernels = re.findall(r"\[L0\] kernel ([^:]+): spillMemSize=(\d+)", logs)
    if (
        not {"dsv41_argmax_rows", "dsv41_moe_fp4_linear"} <= {k for k, _ in kernels}
        or len(kernels) != logs.count("spillMemSize=")
        or "SPIR-V JIT" in logs
        or any(int(size) for _, size in kernels)
    ):
        raise RuntimeError("missing native properties or nonzero spills")
    record.update(kernels=sorted({k for k, _ in kernels}), spill=0)


def m6_capture(a, folder, record, prompts):
    import torch
    from m6_ppl import ROWS, VOCAB, require

    from mxfp4_infer.dsv41 import Engine
    from verifier.m6_dsv41_verifier import audit, traced

    log = folder / "windows.trace"
    with traced(log), (folder / "logits.f32").open("xb") as f:
        engine = Engine(a.model, max_prefill=ROWS)
        for i, ids in enumerate(prompts):
            # Position zero resets token and attention state.
            logits = engine.run(ids.tolist(), start=0, detail=True)["logits"]
            require(
                logits.dtype == torch.float32 and logits.shape == (ROWS, VOCAB),
                "logits",
            )
            logits.contiguous().numpy().tofile(f)
            print("M6 window", i, "captured", flush=True)
        del engine
    record.update(trace=audit([log]), trace_sha256=sha(log))


def capture(a, prompts, meta):
    folder = a.out / a.mode
    folder.mkdir(parents=True, exist_ok=False)
    prompts.numpy().tofile(folder / "inputs.i32")
    record = {"input": meta, "mode": a.mode, "script": sha(Path(__file__))}
    if a.mode == "stock":
        record.update(build_stock(a, folder))
    print(a.mode, "waiting for B70 lock", flush=True)
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
            for p in a.model.iterdir()
            if p.suffix in (".safetensors", ".json")
        }
        if files != json.loads((a.baseline / "checked.json").read_text()):
            raise RuntimeError("checkpoint inventory mismatch")
        if a.mode == "m6":
            record["hashes"] = check_digests()
        record["cold"] = cold(a.model)
        record["gt_idle"] = idle()
        print(a.mode, "starting", flush=True)
        if a.mode == "stock":
            stock_capture(a, folder, record, lock)
        else:
            m6_capture(a, folder, record, prompts)
            if record["hashes"] != check_digests():
                raise RuntimeError("M6 changed during capture")
        record["idle_after"] = idle()
    record["logits"] = sha(folder / "logits.f32")
    save(folder / "result.json", record)


def score(a, prompts, truth, meta):
    import numpy as np
    import torch
    from m6_ppl import ROWS, VOCAB, digest, evaluate, require

    from verifier.m6_dsv41_verifier import audit

    cpu = torch.load(
        a.cpu / "oracle.pt", mmap=True, map_location="cpu", weights_only=True
    )
    require(torch.equal(cpu["ids"], prompts[0]) and digest(cpu["logits"]) == CPU, "CPU")
    report = {"input": meta, "cpu_prefix": evaluate(cpu["logits"], truth[0])}
    report["captures"] = {}
    predictions = {}
    for name in ("stock", "m6"):
        d = a.out / name
        record = json.loads((d / "result.json").read_bytes())
        raw = d / "logits.f32"
        require(record["mode"] == name and record["input"] == meta, "wrong sample")
        require(sha(d / "inputs.i32") == meta["input_sha256"], "wrong prompt file")
        require(
            sha(raw) == record["logits"] and not any(record["cold"][-1].values()),
            "bad capture",
        )
        if name == "stock":
            revision, _, _, hashes = verify_objects(a.baseline)
            require(
                record["revision"] == revision
                and hashes == record["objects"]
                and record["spill"] == 0
                and sha(d / "driver") == record["driver"]
                and sha(Path(__file__).with_name("m6_windows_stock.cc"))
                == record["source"],
                "stock provenance",
            )
        else:
            log = d / "windows.trace"
            require(
                record["hashes"] == check_digests()
                and sha(log) == record["trace_sha256"]
                and audit([log]) == record["trace"],
                "M6 provenance",
            )
        rows = torch.from_numpy(np.memmap(raw, mode="c", dtype="<f4")).view(
            WINDOWS, ROWS, VOCAB
        )
        if name == "stock":
            require(digest(rows[0]) == STOCK, "first window differs from frozen stock")
        scores = [evaluate(x, y) for x, y in zip(rows, truth)]
        predictions[name] = rows.argmax(-1)
        losses = [loss for window in scores for loss in window["nll_nats"]]
        report["captures"][name] = {
            "result_sha256": sha(d / "result.json"),
            "logits": record["logits"],
            "windows": scores,
            "count": len(losses),
            "ppl": math.exp(math.fsum(losses) / len(losses)),
            "heldout_ppl": math.exp(math.fsum(losses[ROWS:]) / (len(losses) - ROWS)),
            "top1_correct": sum(x["top1_correct"] for x in scores),
        }
    report["top1_differences"] = (
        (predictions["stock"] != predictions["m6"]).sum(1).tolist()
    )
    for key in ("ppl", "heldout_ppl"):
        records = report["captures"]
        report[key + "_delta_percent"] = 100 * (
            records["m6"][key] / records["stock"][key] - 1
        )
    save(a.out / "scores.json", report)
    print("CPU prefix", report["cpu_prefix"]["ppl"])
    for name, rec in report["captures"].items():
        print(
            name,
            "all",
            rec["ppl"],
            "novel",
            rec["heldout_ppl"],
            "correct",
            rec["top1_correct"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["stock", "m6", "score", "inventory"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cpu", type=Path, default=BUILD / "cpu128")
    p.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    p.add_argument(
        "--corpus",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/m4-corpus/test.txt",
    )
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    a = p.parse_args()
    a.out, a.baseline = a.out.resolve(), a.baseline.resolve()
    if a.mode == "m6":
        os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
        cwd=ROOT,
        check=True,
    )
    prompts, truth, meta = windows(a)
    print(json.dumps(meta), flush=True)
    if a.mode == "score":
        score(a, prompts, truth, meta)
    elif a.mode != "inventory":
        capture(a, prompts, meta)


if __name__ == "__main__":
    main()

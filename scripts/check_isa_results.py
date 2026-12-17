"""Offline ISA and M1/M2 evidence checks, plus an exact cross-version M5 replay check."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
from statistics import median
import tarfile

from check_m5_results import check as check_m5
from isa_inventory import UNITS, read_asm


TRIALS = Path("benchmarks/isa_trials")
M5 = Path("benchmarks/m5_results")


def load(path):
    return json.loads(path.read_text())


def inventory(root):
    # Read archived assembly directly. No extraction or compiler is needed.
    tables = {"m5": [], "isa": []}
    counts = Counter()
    with tarfile.open(TRIALS / "xe2-asm.tar.gz") as archive:
        for info in archive:
            version, unit, filename = info.name.split("/")
            assert info.isfile() and unit in UNITS and filename.endswith(".asm")
            data = archive.extractfile(info).read()
            counts[version] += 1
            for record in read_asm(data, filename):
                tables[version].append(dict(unit=unit, **{k: str(v) for k, v in record.items()}))
    for version, rows in tables.items():
        with (TRIALS / f"{version}.csv").open() as file:
            expected = list(csv.DictReader(file))

        def key(row):
            return row["unit"], row["kernel"], row["start"]

        assert sorted(rows, key=key) == sorted(expected, key=key)
        assert len({(r["unit"], r["kernel"]) for r in rows}) == counts[version]
        assert {r["unit"] for r in rows} == set(UNITS)
    final = tables["isa"]
    assert {r["grf"] for r in final} == {"128"}
    for unit in UNITS:
        log = (root / f"{unit}-igc.log").read_text()
        n = len({r["kernel"] for r in final if r["unit"] == unit})
        assert re.findall(r"grf_count:\s+(\d+)", log) == ["128"] * n
    with (TRIALS / "head/assembly.csv").open() as file:
        for entry in csv.DictReader(file):
            version = "isa" if entry["version"] == "fast" else "m5"
            kernel, = [r for r in tables[version] if r["sha256"] == entry["sha256"]]
            assert kernel["length"] == entry["loop"] and kernel["igc"] == entry["kernel"]
    bf = [r for r in final if r["unit"] in ("decode", "prefill", "moe", "dynamic")
          and int(r["dpas"]) and "ILb1" in r["kernel"]]
    assert len(bf) == 58 and all(r["mul"] == r["macl"] == "0" for r in bf)
    for version, rows in tables.items():
        mx = [r for r in rows if r["unit"] == "mxfp8"]
        assert len(mx) == 5 and all(r["goto"] == ("64" if version == "m5" else "0") for r in mx)
    print(f"{counts['m5']} control and {counts['isa']} final Xe2 kernels, {len(bf)} BF16 MXFP4 loops")


def dense(root):
    probes = (root / "m1.trace").read_text().splitlines()
    assert len(probes) == 58 and all(p.startswith("probe ") for p in probes[::2])
    assert all(p.startswith("ZE_METADATA spill=0 ") for p in probes[1::2])
    m1 = load(root / "m1.json")
    shapes = {(r["m"], r["n"], r["k"], r["dtype"]) for r in load(TRIALS / "control/m1.json")}
    assert len(shapes) == 29

    def validate(rows):
        assert len(rows) == 29 and {(r["m"], r["n"], r["k"], r["dtype"]) for r in rows} == shapes
        assert all(r["us"] > 0 and math.isclose(r["tflops"], 2*r["m"]*r["n"]*r["k"]/r["us"]/1e6)
                   for r in rows)

    validate(m1)
    launches = 0
    seeds = set()
    for mode in ("score", "audit"):
        assert (root / f"dense-{mode}.status").read_text().strip() == "PASS"
        log = (root / f"m1-{mode}.log").read_text()
        assert log.count("ALL 9 MXFP4") == 4 and log.count("Fresh gate") == (3 if mode == "audit" else 0)
        seed, = set(re.findall(r"^Additional full oracle.*seed=(\d+)", log, re.M))
        assert seed not in seeds
        seeds.add(seed)
        for kind in ("fused", "bucketed"):
            stem = root / f"m2-{kind}-{mode}"
            log = stem.with_suffix(".log").read_text()
            seed, = re.findall(r"^Device .*B70.* seed (\d+) backend ", log, re.M)
            if mode == "audit":
                assert seed not in seeds
            seeds.add(seed)
            assert len(re.findall(r"^OK \S+/edge/", log, re.M)) == 6
            rows = load(stem.with_suffix(".json"))
            assert len(rows) == 28 and log.rstrip().endswith("28 full cases")
            assert all(r["max_rel"] <= .001 and r["spill"] == 0 for r in rows)
            if mode == "score":
                assert all(r["us"] > 0 and math.isclose(r["bw"], r["unique_bytes"]/r["us"]/1000)
                           for r in rows)
            stats = re.findall(r"^probe \S+ launches (\d+) max_spill (\d+)", log, re.M)
            assert len(stats) == 114 and all(int(n) > 0 and s == "0" for n, s in stats)
            launches += sum(int(n) for n, _ in stats)
    print(f"M1 29 and M2 {launches} traced launches, zero spills")
    logged = (TRIALS / "control/paired.log").read_text()
    assert logged.rstrip().endswith("PASS")
    pairs_info = re.findall(r"Pair (\d+) (m5|isa) ([a-f0-9]+) seed=(\d+)", logged)
    assert len(pairs_info) == 12 and len(set(entry[3] for entry in pairs_info)) == 6
    commits = {"isa": (root / "commit.txt").read_text().strip(),
               "m5": (TRIALS / "control/commit.txt").read_text().strip()}
    control, replay = [load(root / f"component/dense-{tag}.json") for tag in ("m5", "isa")]
    assert (control["commit"], replay["commit"]) == (commits["m5"], commits["isa"])
    assert control["seed"] == replay["seed"] and control["rows"] == replay["rows"]
    assert str(replay["seed"]) not in seeds
    rows = replay["rows"]
    assert len(rows) == len(shapes)
    assert {(r["m"], r["n"], r["k"], r["dtype"]) for r in rows} == {
        (m, n, k, "torch." + dt) for m, n, k, dt in shapes}
    assert all(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in rows)
    print(f"All {sum(r['m'] * r['n'] for r in rows):,} dense output values match M5 by SHA-256")
    for index, (i, tag, commit, seed) in enumerate(pairs_info):
        assert int(i) == index // 2 + 1 and commits[tag] == commit
        assert tag == ("m5", "isa", "isa", "m5")[index % 4]
        assert f"seed={seed}" in (TRIALS / f"control/pairs/{i}-{tag}.log").read_text()
    for tag in ("m5", "isa"):
        pairs = [load(TRIALS / f"control/pairs/{i}-{tag}.json") for i in range(1, 7)]
        for trial in pairs:
            validate(trial)
        for dt in ("bfloat16", "float16"):
            vals = [median(r["tflops"] for run in pairs for r in run if r["dtype"] == dt and r["m"] == m)
                    for m in (512, 2048)]
            print(f"{tag} {dt} paired TFLOPS {vals[0]:.3f} {vals[1]:.3f}")


def components(root):
    digest = (root / "native.sha256").read_text()
    head = load(root / "component/head.json")
    assert head["binary"] in digest and head["bytes"] == 622329856
    for index in (1, 2):
        old, new = [load(TRIALS / f"head/{label}-{index}.json") for label in ("m5", "fast")]
        assert new["seed"] == old["seed"]
        for b in ("1", "8", "16"):
            assert new["rows"][b]["sha256"] == old["rows"][b]["sha256"]
            for trial in (old, new):
                row = trial["rows"][b]
                assert len(row["ns"]) == 31 and min(row["ns"]) > 0
                assert row["median_ns"] == median(row["ns"])
                assert row["GB_s"] == round(head["bytes"] / row["median_ns"], 2)
            if index == 1:
                assert head["seed"] == old["seed"]
                assert head["rows"][b]["sha256"] == old["rows"][b]["sha256"]

    old, trial = [load(TRIALS / f"mxfp8/{t}.json") for t in ("m5", "isa")]
    new = load(root / "component/mxfp8.json")
    assert old["seed"] == trial["seed"] == new["seed"]
    counts = load(TRIALS / "mxfp8/count.json")
    for kind in ("qkv", "o"):
        layers = counts[kind]["layers"]
        assert len(layers) == 48
        assert counts[kind]["total"] == {k: sum(r[k] for r in layers) for k in layers[0]}
        for r in layers:
            assert r["weights"] == 256 * r["groups"]
            assert r["misses"] == r["zero_only"] + r["sub_only"] + r["both"]
        for b in ("1", "4", "8", "9", "16", "128", "512"):
            assert new[kind][b]["sha256"] == old[kind][b]["sha256"] == trial[kind][b]["sha256"]
    for label in ("pair", "final"):
        log = (TRIALS / f"gqa/{label}.trace").read_text()
        assert re.findall(r"^ZE_METADATA spill=(\d+)", log, re.M) == ["0"] * 60
        lines = (TRIALS / f"gqa/{label}.jsonl").read_text().splitlines()
        assert len(lines) == 16
        for row in map(json.loads, lines[1:]):
            assert row["identical"] and row["us"] == [round(median(v)/48000, 3) for v in row["ns_48"]]
    print("Head, MXFP8 and GQA component comparisons passed")


def same_outputs(root):
    assert int(re.search(r"(\d+) passed", (root / "tests.log").read_text())[1]) >= 113
    assert load(root / "traffic.json") == load(M5 / "traffic.json")
    for mode in ("serial", "prefill", "batches"):
        before, after = [load(d / f"{mode}.json") for d in (M5, root)]
        for b in (("8", "16") if mode == "batches" else (None,)):
            hashes = [(r[b] if b else r)["corpus"]["logit_hash"] for r in (before, after)]
            assert hashes[0] == hashes[1], (mode, b)
    wins = tokens = suffix = 0
    comparison = {}
    for mode in ("b1", "b8", "b16", "code"):
        assert load(root / f"baseline/{mode}.json") == load(M5 / f"baseline/{mode}.json")
        base, old, new = [
            {(r["prompt"], r["tg"], r["k"]): r for r in load(d / f"{mode}.json")["rows"]}
            for d in (root / "baseline", M5, root)]
        assert base.keys() == old.keys() == new.keys()
        for key, v in new.items():
            assert all(old[key][k] == v[k] for k in ("first", "output_with_suffix_hash", "prompt_hash"))
            rates = [r["tokens_per_s"] for r in (base[key], old[key], v)]
            gain = 100 * (rates[2] / rates[1] - 1)
            comparison[(mode, *key)] = [*(f"{r:.6f}" for r in rates), f"{gain:.4f}"]
            wins += gain > 0
            if v["k"]:
                tokens += v["tg"] * len(v["trials"])
                suffix += 2 * len(v["trials"])
    with (root / "comparison.csv").open() as file:
        for mode, p, n, k, *values in list(csv.reader(file))[1:]:
            assert comparison.pop((mode, int(p), int(n), int(k))) == values
    assert not comparison
    assert (root / "live.json").is_file()
    assert load(root / "ending.json") == load(M5 / "ending.json")
    for path in (M5, root):
        rows = load(path / "live.json")["rows"]
        edits = [r for r in rows if r["prompt"] == 512 and r["k"] == 8]
        assert len(edits) == 3 and all(r["post_first"] == 454 for r in edits)
        print(f"{path} 512 k=8 through EOS {454e9 / median(r['ns'] for r in edits):.3f} tok/s")
    print(f"{tokens:,} speculative tokens plus {suffix} suffix IDs, zero mismatches")
    print(f"Exact M5 corpus logits and generated outputs, {wins}/36 throughput improvements")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("benchmarks/isa_results"))
    output = parser.parse_args().root
    inventory(output)
    dense(output)
    components(output)
    check_m5(output)
    same_outputs(output)
    print("ISA PASS")

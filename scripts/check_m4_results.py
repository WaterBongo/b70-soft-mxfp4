"""Cross-check saved evidence on a CPU. No model execution or grading changes."""
import argparse
from hashlib import sha256
import json
from math import exp, fsum, isclose
from pathlib import Path
from statistics import median


def check(root):
    def read(name):
        return json.loads((root / f"{name}.json").read_text())

    def status(name):
        assert (root / f"{name}.status").read_text().strip() == "PASS", name

    for name in ("parity", "parity-offload", "tests", "probe", "probe-offload",
                 "spec", "audit", "bandwidth", "math-resident", "math-offload", "demo"):
        status(name)
    for mode in ("reference", "resident", "offload", "math-reference"):
        if (root / f"{mode}.status").exists():
            status(mode)
        else:
            key = "worktree" if mode in ("resident", "offload") else mode
            assert "verifier/m4_eval_verifier.py: OK" in (root/f"{key}.preflight").read_text()
    files = [s.split()[1] for s in Path("verifier/M3_MODEL.sha256").read_text().splitlines()]
    assert sorted((root/"checkpoint.log").read_text().splitlines()) == sorted(f+": OK" for f in files)
    ref = read("reference")
    math_ref = read("math-reference")
    for mode in ("reference", "resident", "offload"):
        data = read(mode)
        assert data["mode"] == mode and data["complete"] and data["passed"]
        c = data["corpus"]
        assert c["predictions"] == 8192 and c["context"] == 512
        assert c["token_hash"] == ref["corpus"]["token_hash"]
        for key, values in c["per_token"].items():
            assert len(values) == 8192
            assert isclose(fsum(values)/8192, c["summary"][key])
        assert isclose(exp(c["summary"]["nll"]), c["summary"]["perplexity"])
        grades = data["tasks"]["records"]
        assert len(grades) == 24
        assert len({row["id"] for row in grades}) == 24
        for base, row in zip(ref["tasks"]["records"], grades, strict=True):
            assert (base["id"], base["prompt_ids"]) == (row["id"], row["prompt_ids"])
        for kind in ("code", "math", "tool"):
            subset = [r for r in grades if r["kind"] == kind]
            assert len(subset) == 8 and sum(r["passed"] for r in subset) == data["tasks"]["passed"][kind]
        assert sum(r.get("schema_valid", False) for r in grades) == data["tasks"]["passed"]["schema"]
        math = read("math-"+mode)
        assert math["complete"] and math["budget"] == 512
        assert math["seed"] == math_ref["seed"] == int((root/"math.seed").read_text())
        assert len(math["records"]) == 16
        for a, b in zip(math_ref["records"], math["records"], strict=True):
            assert (a["id"], a["prompt_ids"], a["label"]) == (b["id"], b["prompt_ids"], b["label"])
            assert (b["parsed"] == b["label"]) == b["passed"]
        correct = sum(m["passed"] for m in math["records"])
        assert correct == math["summary"]["all"]["correct"]
        print(mode, "PPL", c["summary"]["perplexity"], data["tasks"]["passed"], "long math", correct)

    for suffix in ("", "-offload"):
        parity = read("parity"+suffix)
        assert parity["passed"] and len(parity["layers"]) == 48 and parity["probe"]["spill"] == 0
        assert all(r["layer"] == j and r["moe_rel_l2"] <= .001 for j, r in enumerate(parity["layers"]))
        probes = read("probe"+suffix)
        assert probes["complete"] and probes["passed"]
        assert [p["length"] for p in probes["probes"]] == [512, *range(1, 10)]
        assert all(p["kernels"] and not p["spilled"] and not p["max_spill"] for p in probes["probes"])
        print("trace"+suffix, sum(p["kernels"] for p in probes["probes"]), "launches")

    spec = read("spec")
    audit = read("audit")
    assert spec["seed"] != audit["seed"]
    for run in (spec, audit):
        assert run["complete"] and run["passed"] and not run["mismatches"]
        assert len(run["cases"]) == 9
        for case in run["cases"]:
            greedy = case["trials"][0]
            assert greedy["k"] == 0 and len(greedy["token_ids"]) == 48 and len(greedy["suffix"]) == 2
            reps = 0 if run["audit"] or case["novel"] else 3
            trials = case["trials"]
            assert len(trials) == (1+reps)*3
            for r in trials:
                assert all(greedy[key] == r[key] for key in ("first", "token_ids", "suffix"))
            for k in (0, 4, 8):
                rows = [r for r in trials if r["k"] == k]
                assert sorted(r["rep"] for r in rows) == list(range(-1, reps))
                if reps:
                    seconds = median(r["decode_s"] for r in rows if r["rep"] >= 0)
                    assert case["summary"][str(k)]["median_s"] == seconds

    bw = read("bandwidth")
    assert bw["spec_sha256"] == sha256((root/"spec.json").read_bytes()).hexdigest()
    assert len(bw["cases"]) == 18 and bw["passed"]
    for row in bw["summary"]:
        cases = [r for r in bw["cases"] if r["k"] == row["k"]
                 and row["category"] in (r["category"], "all")]
        calls = [c for r in cases for c in r["calls"]]
        assert sum(c["emitted"] for c in calls) == len(cases)*48
        assert all(len(c["unique_experts_per_layer"]) == 48 for c in calls)
        size = sum(2459435008 + 2506752*sum(c["unique_experts_per_layer"]) for c in calls)
        assert size == row["logical_weight_bytes"]
        seconds = fsum(r["median_s"] for r in cases)
        assert isclose(row["tokens_per_s"], 48*len(cases)/seconds)
        assert isclose(row["logical_weight_gbps"], size/seconds/1e9)
    status("live")
    live = read("live")
    assert live["passed"] and live["spec_sha256"] == bw["spec_sha256"]
    assert len(live["cases"]) == 6 and len(live["summary"]) == 12
    for c in live["cases"]:
        assert len(c["samples"]) == 12
        assert all(r["tokens"] == c["samples"][0]["tokens"] for r in c["samples"])
        assert all(r["wall_s"] > r["decode_s"] > 0 for r in c["samples"])
    demo = read("demo")["results"]
    assert [r["mode"] for r in demo] == ["resident", "offload", "spec"]
    assert demo[0]["raw_token_ids"] == demo[2]["raw_token_ids"]
    assert all(row["wall_s"] > row["decode_s"] >= 0 for row in demo)
    print("Evidence consistent")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)

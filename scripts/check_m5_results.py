"""Verify archived M5 evidence without a GPU, including full matrix coverage."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


def check(root):
    if not __debug__:
        raise RuntimeError("assertions required")
    for manifest in [*Path("verifier").glob("*VERIFIER.sha256"),
                     *Path("scripts").glob("M4_*.sha256"), *Path("scripts").glob("M5_*.sha256")]:
        for line in manifest.read_text().splitlines():
            digest, path = line.split()
            assert sha256(Path(path).read_bytes()).hexdigest() == digest, path

    def status(folder, mode):
        assert (folder / f"{mode}.status").read_text().strip() == "PASS", mode

    def read(folder, mode):
        status(folder, mode)
        obj = json.loads((folder / f"{mode}.json").read_text())
        assert obj["passed"]
        if mode != "traffic":
            assert obj["complete"] and obj["mode"] == mode and "B70" in obj["device"]
            assert obj["baseline"] == (folder.name == "baseline")
            assert obj["commit"] == (folder / "commit.txt").read_text().strip()
        return obj

    model_files = [line.split()[1] + ": OK" for line in Path("verifier/M3_MODEL.sha256").read_text().splitlines()]
    for folder in (root, root / "baseline"):
        assert sorted((folder / "checkpoint.log").read_text().splitlines()) == sorted(model_files)
        preflight = (folder / "preflight.log").read_text()
        minimum = 4 if folder.name == "baseline" else 11
        assert preflight.count("GT0 idle residency before run") >= minimum
        assert preflight.count("verifier/m5_speed_verifier.py: OK") >= minimum * 2
        for line in (folder / "native.sha256").read_text().splitlines():
            digest, binary = line.split()
            assert len(digest) == 64 and preflight.count(binary + ": OK") >= minimum * 2
    for unit in ("native", "dynamic", "infer", "mxfp8"):
        log = (root / f"{unit}-igc.log").read_text()
        assert set(re.findall(r"grf_count:\s+(\d+)", log)) == {"128"}
    status(root, "tests")
    tests = (root / "tests.log").read_text()
    assert re.search(r"\d+ passed", tests) and " failed" not in tests
    print(tests.strip().splitlines()[-1])

    reference = json.loads(Path("benchmarks/m4_results/reference.json").read_text())["corpus"]
    extra = read(root, "batches")
    seeds = {extra["seed"]}
    decode_hashes = set()
    for mode in ("prefill", "serial", "8", "16"):
        if mode.isdigit():
            run = extra[mode]
            assert run["passed"]
        else:
            run = read(root, mode)
            seeds.add(run["seed"])
        c = run["corpus"]
        if mode != "prefill":
            decode_hashes.add(c["logit_hash"])
        assert c["token_hash"] == reference["token_hash"] and c["text_hash"] == reference["text_hash"]
        assert c["predictions"] == 8192 and c["context"] == 512
        for name, v in c["per_token"].items():
            assert len(v) == 8192 and math.isclose(math.fsum(v) / 8192, c["summary"][name])
        ppl = math.exp(c["summary"]["nll"])
        cosine = c["summary"]["cosine"]
        delta = ppl / reference["summary"]["perplexity"] - 1
        assert math.isclose(ppl, c["summary"]["perplexity"]) and math.isclose(delta, run["relative_ppl_change"])
        assert abs(delta) <= 0.001 and cosine >= 0.999
        print(f"{mode} PPL {ppl:.8f} ({delta:+.5%}), cosine {cosine:.8f}")
    assert len(decode_hashes) == 1, "B1, B8 and B16 logits diverged"
    audit, trace = read(root, "audit"), read(root, "trace")
    seeds.update((audit["seed"], trace["seed"]))
    assert len(seeds) == 5 and 42317 not in seeds
    spec = audit["transcripts"]
    assert spec["passed"] and spec["audit"] and spec["seed"] == audit["seed"]
    assert not spec["mismatches"] and len(spec["cases"]) == 9
    for k in ("4", "8"):
        assert all(spec["coverage"][k][key] > 0 for key in ("verification_calls", "rejected_blocks"))
    for case in spec["cases"]:
        trials = case["trials"]
        assert {t["k"] for t in trials} == {0, 4, 8}
        for t in trials:
            assert len(t["token_ids"]) == 48 and len(t["suffix"]) == 2
            assert all(t[key] == trials[0][key] for key in ("first", "token_ids", "suffix"))
    expected = {(b, s) for b in (1, 8, 16) for s in (range(1, 10) if b == 1 else (1,))}
    assert {(r["batch"], r["rows"], r["prefix"]) for r in audit["equivalence"]} == {
        (b, s, p) for b, s in expected for p in (127, 512, 2048)}
    records = trace["probes"]
    assert {(r["batch"], r["length"]) for r in records if r["path"] == "predict"} == expected
    expected_probes = {(1, 0, s, "all_logits") for s in (128, 512)}
    expected_probes.update((b, 2049 + (s - 1) * s // 2, s, "predict") for b, s in expected)
    for b in (1, 8, 16):
        n = 512 // b
        expected_probes.update((b, p, n, "logits") for p in (0, n, 2048 - n))
        expected_probes.add((b, 2048, 1, "logits"))
    assert len(records) == len(expected_probes) == 25
    assert {(r["batch"], r["start"], r["length"], r["path"]) for r in records} == expected_probes
    assert all(r["kernels"] >= 48 and not r["max_spill"] and not r["spilled"] for r in records)
    print(sum(r["kernels"] for r in records), "launches, zero spills")

    def matrix(folder):
        table = {}
        for mode, b in (("b1", 1), ("b8", 8), ("b16", 16), ("code", 1)):
            run = read(folder, mode)
            assert run["seed"] == 42317
            weights = run["weight_bytes"]
            assert weights["attention"] == (1811939328 if run["baseline"] else 934281216)
            assert weights["all_experts"] == 15401484288 and weights["head"] == 622329856
            keys = {(p, n, k) for p in (128, 512, 2048) for n in (128, 512)
                    for k in ((0, 4, 8) if mode == "code" else (0,))}
            for row in run["rows"]:
                p, n, k = (row[name] for name in ("prompt", "tg", "k"))
                keys.remove((p, n, k))
                assert row["batch"] == b and len(row["first"]) == b
                trials = row["trials"]
                assert [t["rep"] for t in trials] == [0, 1, 2] and min(t["ns"] for t in trials) > 0
                rate = b * n * 1e9 / median(t["ns"] for t in trials)
                assert math.isclose(rate, row["tokens_per_s"])
                if k:
                    assert all(t["calls"] + t["accepted"] == n and t["groups"] > 0 for t in trials)
                table[mode, p, n, k] = row
            assert not keys
        for (mode, p, n, k), row in table.items():
            assert all(row[key] == table[mode, p, n, 0][key]
                       for key in ("first", "output_with_suffix_hash", "prompt_hash"))
        return table

    base, result = matrix(root / "baseline"), matrix(root)
    if (root / "live.json").is_file():
        live = json.loads((root / "live.json").read_text())
        ends = json.loads((root / "ending.json").read_text())
        assert live["passed"] and live["commit"] == (root / "commit.txt").read_text().strip()
        assert len(live["rows"]) == 18 and {r["prompt"] for r in ends["rows"]} == {128, 512, 2048}
        for data in ends["rows"]:
            p = data["prompt"]
            for n in (128, 512):
                row = result["code", p, n, 0]
                assert row["prompt_hash"] == data["prompt_hash"] and row["first"] == [data["first"]]
                assert row["output_with_suffix_hash"] == data["hashes"][str(n)]
            stop = data["first_eos_index"]
            tokens = [data["first"], *data["ids"]]
            assert stop == next((j for j, t in enumerate(tokens) if t in ends["eos"]), None)
            if p in (128, 512):
                assert stop
                digest = sha256(b"".join(t.to_bytes(8, "little") for t in tokens[:stop+1])).hexdigest()
                trials = [t for t in live["rows"] if t["prompt"] == p]
                assert {(t["rep"], t["k"]) for t in trials} == {(i, k) for i in range(3) for k in (0, 4, 8)}
                assert all(t["post_first"] == stop and t["output_hash"] == digest and t["ns"] > 0 for t in trials)
    traffic = read(root, "traffic")["rows"]
    assert len(traffic) == len(result) == len(base) == 36
    by_key = {(r["mode"], r["prompt"], r["tg"], r["k"]): r for r in traffic}
    for key, row in result.items():
        assert row["prompt_hash"] == base[key]["prompt_hash"]
        entry = by_key[key]
        t, hist = entry["totals"], entry["target_lengths"]
        batch, n, p = row["batch"], row["tg"], row["prompt"]
        assert entry["batch"] == batch and sum(hist.values()) == t["calls"]
        assert all(1 <= int(s) <= 1 + row["k"] and count > 0 for s, count in hist.items())
        assert batch * sum(int(s) * count for s, count in hist.items()) == t["target_tokens"]
        assert t["kv_write"] == 98304 * t["target_tokens"]
        if not row["k"]:
            assert t["kv_min_read"] == batch * 98304 * (n * p + n * (n + 1) // 2)
        assert 0 < t["unique_expert_bytes"] <= t["expert_tile_bytes"]
        assert t["calls"] == row["trials"][0].get("calls", row["tg"])
        assert t["issued_matrix_bytes"] == t["calls"] * (934281216 + 25165824 + 622329856) + t["expert_tile_bytes"]
        if key[0] == "b1":
            assert t["issued_matrix_bytes"] == 2544369664 * row["tg"]
        a, b = base[key]["tokens_per_s"], row["tokens_per_s"]
        print(*key, f"M4 {a:.2f} M5 {b:.2f} {b/a:.3f}x")
    print("PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("benchmarks/m5_results"))
    check(p.parse_args().root)

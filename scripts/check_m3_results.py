"""Cross-check a merged M3 evidence directory, including unranked probes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import re


def validate(root):
    def load(name):
        assert (root / f"{name}.status").read_text().strip() == "PASS", name
        return json.loads((root / f"{name}.json").read_text())

    digest = (root / "commit.txt").read_text().strip()
    assert re.fullmatch("[0-9a-f]{40}", digest)
    names = {s.split()[1] for s in Path("verifier/M3_MODEL.sha256").read_text().splitlines()}
    assert sorted((root/"checkpoint.log").read_text().splitlines()) == sorted(n+": OK" for n in names)
    assert (root/"igc.log").read_text().count("grf_count:       128") == 3
    hashes = {}
    for suffix in ("", "-offload"):
        parity = load("parity"+suffix)
        assert parity["passed"] and len(parity["layers"]) == 48
        assert len(parity["prompts"]) == 8
        assert parity["probe"]["spill"] == 0 and all(
            r["layer"] == j and r["moe_rel_l2"] <= .001 for j,r in enumerate(parity["layers"]))
        for m in ("logits", "cached_vs_reference", "cached_vs_full"):
            assert parity[m]["cosine"] > .98
        print(suffix or "resident", "top1", parity["logits"]["top1"],
              "worst local", max(r["moe_rel_l2"] for r in parity["layers"]))
        context = load("context"+suffix)
        assert context["passed"] and len(context["cases"]) == 2
        for c in context["cases"]:
            assert len(c["layers"]) == 48 and len(c["comparisons"]) == 5
            assert all(k["cosine"] > .98 for k in c["comparisons"].values())
        timing = load("timing"+suffix)
        assert timing["offload"] == bool(suffix)
        expected = {(1,128), (8,128)}
        if not suffix:
            expected.update(((1,512), (1,2048)))
        assert {(r["batch"],r["prompt_tokens"]) for r in timing["cases"]} == expected
        for case in timing["cases"]:
            b, n = case["batch"], case["prompt_tokens"]
            samples = case["samples"]
            assert len(samples) == (3 if suffix else 5)
            for i, r in enumerate(samples):
                assert r["position"] == n+16 and len(r["token_ids"]) == b
                assert all(len(row) == 17 for row in r["token_ids"])
                assert hashes.setdefault((b,n,i),r["prompt_sha256"]) == r["prompt_sha256"]
                assert abs(r["tokens_per_s"]*r["decode_ms"]-b*16*1000) < 1.e-6
                if suffix:
                    assert len(r["expert_misses"]) == 17 and sum(r["expert_misses"]) > 0
            for key, value in case["median"].items():
                assert value == median(r[key] for r in samples)
        diagnostics = load("diagnostics"+suffix)
        assert {(r["batch"],r["prompt_tokens"]) for r in diagnostics} == {
            (1,128), (8,128), (1,512), (1,2048)}
        for d in diagnostics:
            for phase in ("prefill", "decode"):
                r = d[phase]
                assert r["kernels"] and r["max_spill"] == 0, (phase, r["spilled"])
                if suffix:
                    assert len(r["fetched_per_layer"]) == 48
                    assert r["payload_bytes"] == sum(r["fetched_per_layer"])*2506752 > 0
                else:
                    assert not r["payload_bytes"]
                    if phase == "decode":
                        assert not r["copy_commands"]
    for name in ("examples", "examples-offload"):
        examples = load(name)["results"]
        assert len(examples) == 3
        for item in examples:
            assert item["token_ids"] == item["raw_token_ids"][:len(item["token_ids"])]
            assert item["text"].strip() and item["finish_reason"] == "eos"
        print(name, [hashlib.sha256(i["text"].encode()).hexdigest()[:10] for i in examples])
    print("PASS", digest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    validate(parser.parse_args().evidence)

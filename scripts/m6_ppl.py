"""Teacher-forced WikiText-2 prefix audit with the M6 tokenizer and BOS.

Use the stock and M6 capture scripts separately under their own GPU lock.
No generated tokens, EOS masking, calibration, or GPU work occur in this scorer.
This short-prefix diagnostic is separate from the locked M6 pass criteria.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import torch
from tokenizers import Tokenizer

from verifier.m6_dsv41_verifier import GOLD, PROMPTS, compare, digest, prompt, require

CORPUS = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
ROWS = 128
VOCAB = 129280


def inputs(a):
    # Row t predicts the token at t+1. Use the pinned longer stream to avoid
    # dropping the last row or deriving its target from any engine's prediction.
    a.p = ROWS
    ids = prompt(a)
    a.p = 512
    stream = prompt(a)
    data = a.corpus.read_bytes()
    require(hashlib.sha256(data).hexdigest() == CORPUS, "WT2 corpus changed")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    bos = json.loads((a.model / "config.json").read_text())["bos_token_id"]
    wt2 = [bos] + tok.encode(data.decode("utf-8"), add_special_tokens=False).ids
    require(
        len(ids) == ROWS and stream[:ROWS] == ids and wt2[:512] == stream,
        "tokenization or prefix mismatch",
    )
    return torch.tensor(ids), torch.tensor(stream[1 : ROWS + 1])


def read_capture(path, stock=False):
    record = json.loads((path / "result.json").read_text())
    require(record["input"] == PROMPTS[ROWS], "unexpected prompt digest")
    if stock:
        require(
            record["revision"] == "af54ae12c44184c882c3675c7eaee80c9848268b"
            and record["spill_bytes"] == record["cold"]["resident_after"] == 0,
            "bad stock run",
        )
    else:
        require(
            record["trace"]["spill"] == 0
            and record["trace"]["grf"] == 128
            and not any(record["cold"][-1].values()),
            "bad M6 run",
        )
    rows = torch.from_numpy(np.fromfile(path / "logits.f32", dtype="<f4")).view(
        ROWS, VOCAB
    )
    require(digest(rows) == record["logits"], "capture digest mismatch")
    return rows


def evaluate(rows, truth):
    require(
        rows.shape == (ROWS, VOCAB)
        and rows.dtype == torch.float32
        and torch.isfinite(rows).all(),
        "incomplete or invalid logits",
    )
    x = rows.double()
    nll = torch.logsumexp(x, dim=1) - x[torch.arange(ROWS), truth]
    loss = float(nll.mean())
    return {
        "sha256": digest(rows),
        "mean_nll_nats": loss,
        "ppl": math.exp(loss),
        "top1_correct": int((rows.argmax(1) == truth).sum()),
        "nll_nats": nll.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/m4-corpus/test.txt",
    )
    parser.add_argument("--cpu", type=Path, default=ROOT / "build/m6/cpu128")
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--m6", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    report = score_captures(a)
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    for name, score in report["engines"].items():
        print(
            name, "PPL", score["ppl"], "correct top1", score["top1_correct"], "/", ROWS
        )
    print(
        json.dumps(
            {
                "comparisons": report["comparisons"],
                "stock_last_vs_archived": report["stock_last_vs_archived"],
            },
            indent=2,
        )
    )


def score_captures(a):
    """Recompute scores from all raw rows, validating each input first."""
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
        cwd=ROOT,
        check=True,
    )
    ids, truth = inputs(a)
    oracle = torch.load(
        a.cpu / "oracle.pt", weights_only=True, map_location="cpu", mmap=True
    )
    reference = oracle["logits"]
    require(
        torch.equal(ids, oracle["ids"])
        and digest(reference)
        == json.loads((a.cpu / "result.json").read_text())["logits_digest"],
        "wrong CPU oracle",
    )
    rows = {"cpu": reference, "stock": read_capture(a.stock, True)}
    if a.m6:
        rows["m6"] = read_capture(a.m6)
    scores = {k: evaluate(v, truth) for k, v in rows.items()}
    pairs = {}
    for key, candidate in rows.items():
        for ref, baseline in rows.items():
            if ref == key:
                break
            stats = compare(baseline, candidate)
            change = 100 * (scores[key]["ppl"] / scores[ref]["ppl"] - 1)
            # By the triangle inequality, at least one relative error
            # against these two references must reach this lower bound.
            norm_a = baseline.double().norm().item()
            norm_b = candidate.double().norm().item()
            stats.update(
                min_joint_relative_l2=stats["rel_l2"] * norm_a / (norm_a + norm_b),
                ppl_delta_percent=change,
                within_0p1_percent=abs(change) <= 0.1,
                top1_differences=int((baseline.argmax(1) != candidate.argmax(1)).sum()),
            )
            pairs[f"{key}_vs_{ref}"] = stats
    (gold,) = (a.baseline / "runs").glob("p128-parity*-stock/logits.f32")
    require(
        hashlib.sha256(gold.read_bytes()).hexdigest() == GOLD[ROWS],
        "stock gold changed",
    )
    last = torch.from_numpy(np.fromfile(gold, dtype="<f4", count=VOCAB)).view(1, VOCAB)
    boundary = compare(last, rows["stock"][-1:])
    boundary["bit_diffs"] = int(
        (last.view(torch.int32) != rows["stock"][-1:].view(torch.int32)).sum()
    )
    report = {
        "corpus": CORPUS,
        "prefix_sha256": PROMPTS[ROWS],
        "target_sha256": digest(truth.int()),
        "count": ROWS,
        "target_ids": truth.tolist(),
        "engines": scores,
        "comparisons": pairs,
        "stock_last_vs_archived": boundary,
    }
    return report


if __name__ == "__main__":
    main()

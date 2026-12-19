import copy
import math

import pytest

from verifier import m6_v3_verifier as v3


def test_exact_hash_and_strict_quality_independent_of_stock():
    r = {"ppl": 2.0, "sha256": v3.P128, "nll_nats": [math.log(2.0)] * 128}
    sample = {
        "gpu": r,
        "cpu": r,
        "strict_prefix_metrics_pass": True,
        "ppl_delta_percent": 0.0,
        "mean_cosine": 1.0,
        "rel_l2": 0.0,
        "ndiff": 0,
        "beats_stock": True,
    }
    rows = [copy.deepcopy(sample) for _ in range(4)]
    assert v3.quality(rows)["passed"]
    rows[0]["strict_prefix_metrics_pass"] = False
    assert not v3.quality(rows)["passed"]
    rows[0]["strict_prefix_metrics_pass"] = True
    rows[0]["gpu"] = {**r, "sha256": "wrong"}
    assert not v3.quality(rows)["passed"]
    with pytest.raises(RuntimeError):
        v3.quality(rows[:3])


def test_pool_uses_target_log_likelihoods():
    rows = [{"nll_nats": [math.log(ppl)] * 128} for ppl in (1, 2, 4, 8)]
    assert v3.pool(rows) == pytest.approx(64**0.25)


def test_isa_verdict_includes_all_hot_loops(monkeypatch):
    monkeypatch.setattr(
        v3.v2, "coverage", lambda *args: {"passed": True, "compiled": 1}
    )
    monkeypatch.setattr(v3.isa_m6, "resolve", lambda p: p)
    rows = [
        {"scope": "entry", "mul_acc": 1, "macl": 1},
        {"scope": "K", "mul_acc": 0, "macl": 1},
    ]
    monkeypatch.setattr(v3.isa_m6, "inventory", lambda *args: rows)
    assert not v3.coverage([], {})["passed"]
    rows[1].update(macl=0, mul_acc=1)
    assert not v3.coverage([], {})["passed"]
    rows[1]["mul_acc"] = 0
    assert v3.coverage([], {})["passed"]

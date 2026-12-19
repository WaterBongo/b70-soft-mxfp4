"""CPU-only regression tests for the additive M6 gates."""
import json
from types import SimpleNamespace

import pytest
import torch

from verifier import m6_v2_verifier as v2


def test_strict_layer_gate():
    ref = torch.ones(8, 4)
    assert v2.layer_metric(ref, ref * 1.0009)["passed"]
    assert not v2.layer_metric(ref, ref * 1.0011)["passed"]
    with pytest.raises(RuntimeError, match="non-finite"):
        v2.layer_metric(ref, ref * torch.nan)


def test_cpu_ppl_both_directions_and_cosine(monkeypatch):
    monkeypatch.setattr(v2, "ROWS", 2)
    monkeypatch.setattr(v2, "VOCAB", 2)
    rows = torch.tensor([[0.25, 0.75], [0.75, 0.25]])
    truth = torch.tensor([0, 1])
    assert v2.evaluate(rows, rows, truth)["passed"]
    for delta in (0.01, -0.01):
        observed = rows.clone()
        observed[[0, 1], truth] += delta
        result = v2.evaluate(rows, observed, truth)
        assert abs(result["ppl_delta_percent"]) > 0.1
        assert result["mean_cosine"] > 0.999 and not result["passed"]
    shifted = v2.evaluate(rows, rows - 2, truth)
    assert shifted["ppl_delta_percent"] == pytest.approx(0)
    assert not shifted["passed"]


def test_greedy_identical_history(monkeypatch, tmp_path):
    monkeypatch.setattr(v2, "BUILD", tmp_path)
    monkeypatch.setattr(v2, "write_fixture", lambda *args: torch.tensor([1, 0, 1]))
    calls = []

    class Engine:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, chunk, start=0, greedy=False):
            calls.append((chunk, start))
            token = start % 2
            if greedy:
                return {"token": 1 - token}
            return {"logits": torch.eye(2)[token : token + 1]}

    result = v2.greedy(SimpleNamespace(seed=157), Engine)
    assert not result["passed"]
    assert calls[:5] == calls[5:]
    assert [x[1] for x in calls[:5]] == [0, 3, 4, 5, 6]


def test_trace_provenance_and_spill(monkeypatch, tmp_path):
    monkeypatch.setattr(v2, "BUILD", tmp_path)
    monkeypatch.setattr(v2.v1, "BUILD", tmp_path)
    for key in ("igc", "dump"):
        (tmp_path / f"{key}_path").write_text(str(tmp_path))
    (tmp_path / "a.zeinfo").write_text(
        "kernels:\n  - name: a\n    execution_env:\n      grf_count: 128\n"
    )
    path = tmp_path / "mini.json.trace"
    path.write_text("ZE_METADATA spill=0 private=0 local=0 simd=16 name=a\n")
    receipt = dict(
        hashes={}, mode="mini", trace=v2.v1.audit([path]), trace_sha256=v2.sha(path)
    )
    path.with_suffix("").write_text(json.dumps(receipt))
    assert v2.coverage([path], {})["passed"]
    with pytest.raises(RuntimeError, match="mixed build"):
        v2.coverage([path], {"binary": "changed"})
    path.write_text(path.read_text().replace("spill=0", "spill=1"))
    with pytest.raises(RuntimeError, match="trace digest"):
        v2.coverage([path], {})
    with pytest.raises(RuntimeError, match="spilling"):
        v2.v1.audit([path])

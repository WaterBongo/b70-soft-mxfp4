"""V4 keeps every V3 policy except the historical GPU hash requirement."""

import pytest

from verifier import m6_v4_verifier as v4


def test_fresh_seeds_have_no_duplicates(monkeypatch):
    draws = iter([1896557589, 51, 51, 82, 7, 13, 19])
    monkeypatch.setattr(v4.secrets, "randbits", lambda n: next(draws))
    assert v4.draw_seeds() == [*v4.v3.REGRESSION_SEEDS, 1896557589, 51, 82, 7, 13, 19]


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("historical", [True, False])
def test_only_strict_ieee_controls_p128(monkeypatch, strict, historical):
    record = {
        "passed": strict and historical,
        "strict_p128": strict,
        "p128_exact": historical,
    }
    monkeypatch.setattr(v4.v3, "cpu_ppl", lambda *args: record)
    assert v4.cpu_ppl(None, None) == {**record, "passed": strict}
    assert record["passed"] == (strict and historical)


def test_inherited_gates():
    for key in ("layers", "greedy", "mini"):
        assert v4.WORKLOADS[key] is v4.v3.WORKLOADS[key]
    assert v4.WORKLOADS["cpu_ppl"] is v4.cpu_ppl

"""CPU-only checks for PTI pairing and interval arithmetic."""

from m6_xray_report import Row, breakdown, operations, stats


def test_overlap_is_counted_once():
    spans = [
        Row("K", -500, 2_000, 10, 0, 0, "DsvLinear"),
        Row("K", 1_500, 3_000, 20, 0, 0, "DsvLinear"),
        Row("M", 2_000, 6_000, 30, 18_800_640, 1, "copy"),
        Row("H", 1_000, 7_000, 0, 19, 0, "expert_read"),
        Row("H", 5_000, 8_000, 0, 0, 0, "pack"),
        Row("H", 4_000, 9_000, 0, 0, 0, "wait_cold"),
    ]
    z = breakdown(spans, 0, 10_000, 1)
    assert z["exclusive_ms"] == {
        "ccs": 0.003,
        "expert_bcs": 0.003,
        "direct_io": 0.001,
        "packing": 0.001,
        "main_wait": 0.001,
        "rest": 0.001,
    }
    assert z["busy_ms"]["direct_io"] == 0.006
    assert z["overlap_ms"]["expert_bcs+direct_io"] == 0.004


def test_pair_by_append_even_if_kernels_execute_later():
    spans = [
        Row("H", 0, 100, 0, 1_000, 0, "wq_a"),
        Row("H", 100, 200, 0, 3_000, 0, "wq_b"),
        Row("K", 100, 105, 30, 0, 0, "DsvAct"),
        Row("K", 110, 120, 80, 0, 0, "DsvLinear"),
        Row("K", 130, 145, 100, 0, 0, "DsvLinear"),
    ]
    z = operations(spans, 1, 400)
    assert z["wq_a"]["op_ns"] == 15
    assert z["wq_a"]["matrix_GB_s"] == 100
    assert z["wq_b"]["matrix_pct"] == 50
    assert operations(spans[:-1], 1, 400)["wq_b"]["unmatched"] == 1


def test_stats_for_even_step_count():
    z = stats([100, 111, 87, 99])
    assert z["median"] == 99.5 and z["p95"] == 111

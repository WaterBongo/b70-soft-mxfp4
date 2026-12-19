"""Host and cgroup limits must leave RAM for the runtime and DMA windows."""

import pytest

from mxfp4_infer.dsv41 import _host_slots


def test_bank_bounds(tmp_path):
    mem = tmp_path / "meminfo"
    mem.write_text("MemTotal: 128000000 kB\nMemAvailable: 120000000 kB\n")

    def slots(n=None):
        return _host_slots(5120, 2304, n, meminfo=mem, cgroup=tmp_path)

    full = slots()
    assert 5700 < full <= (104 << 30) // 18800640
    assert slots(384) == 384
    (tmp_path / "memory.max").write_text(str(64 << 30))
    (tmp_path / "memory.current").write_text(str(28 << 30))
    assert slots() < full // 2
    with pytest.raises(ValueError):
        slots(full)
    (tmp_path / "memory.current").write_text(str(59 << 30))
    with pytest.raises(ValueError):
        slots()

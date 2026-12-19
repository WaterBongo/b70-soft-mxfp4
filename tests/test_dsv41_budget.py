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


def test_inherited_memory_limit(tmp_path):
    mem, group = tmp_path / "meminfo", tmp_path / "membership"
    mem.write_text("MemTotal: 128000000 kB\nMemAvailable: 120000000 kB\n")
    group.write_text("0::/user.slice/session.scope\n")
    parent = tmp_path / "user.slice"
    leaf = parent / "session.scope"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text("max\n")
    (parent / "memory.max").write_text(str(64 << 30))
    (parent / "memory.current").write_text(str(28 << 30))
    slots = _host_slots(
        5120, 2304, None, meminfo=mem, cgroup=tmp_path, membership=group
    )
    assert slots == (28 << 30) // 18808832

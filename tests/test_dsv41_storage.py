"""CPU-only checks of raw V4.1 checkpoint offsets, with no Torch dependency."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
layout = runpy.run_path(str(ROOT / "mxfp4_infer/dsv41/storage.py"))["layout"]


def checkpoint(path, corrupt=None):
    """Two experts whose lexical and physical orders disagree, plus Engram."""
    config = dict(
        hidden_size=64,
        moe_intermediate_size=32,
        n_routed_experts=2,
        num_hidden_layers=1,
        engram_layer_ids=[0],
        engram_num_embeddings=[5],
    )
    shard = "model.safetensors"
    header = {}
    data = bytearray()

    def add(key, dtype, rows, cols, marker):
        start = len(data)
        data.extend(bytes([marker]) * rows * cols)
        header[key] = dict(
            dtype=dtype, shape=[rows, cols], data_offsets=[start, len(data)]
        )

    for suffix, dtype, pack in (("scale", "F8_E8M0", 32), ("weight", "I8", 2)):
        for expert in (1, 0):
            for w, (n, k) in enumerate(((32, 64), (64, 32), (32, 64)), 1):
                name = f"layers.0.ffn.experts.{expert}.w{w}.{suffix}"
                add(name, dtype, n, k // pack, pack + 10 * expert + w)
    add("layers.0.engram.embed.weight", "F8_E4M3", 5, 256, 21)
    add("layers.0.engram.embed.scale", "F8_E8M0", 5, 8, 22)
    if corrupt:
        corrupt(header["layers.0.ffn.experts.0.w2.weight"])
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    (path / shard).write_bytes(len(h).to_bytes(8, "little") + h + data)
    (path / "config.json").write_text(json.dumps({"text_config": config}))
    index = {"weight_map": dict.fromkeys(header, shard)}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path / shard


def test_physical_offsets(tmp_path):
    shard = checkpoint(tmp_path)
    data = shard.read_bytes()
    paths, experts, tables = layout(tmp_path)
    assert paths == [str(shard.resolve())]
    assert len(experts) == 2
    for e, (fid, w, s) in enumerate(experts):
        assert fid == 0
        for j in range(3):
            assert data[w + j * 1024] == 2 + 10 * e + j + 1
            assert data[s + j * 64] == 32 + 10 * e + j + 1
    ((layer, fid, w, s, rows),) = tables
    assert (layer, fid, rows) == (0, 0, 5)
    assert data[w : w + 5 * 256] == bytes([21]) * (5 * 256)
    assert data[s : s + 5 * 8] == bytes([22]) * (5 * 8)


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.update(dtype="U8"),
        lambda t: t.update(shape=[32, 32]),
        lambda t: t.update(data_offsets=[x + 1 for x in t["data_offsets"]]),
        lambda t: t.update(data_offsets=[-1, 1023]),
        lambda t: t.update(data_offsets=[100000, 101024]),
    ],
)
def test_reject_corrupt_expert(tmp_path, change):
    checkpoint(tmp_path, change)
    with pytest.raises(ValueError):
        layout(tmp_path)


def test_truncated_table(tmp_path):
    shard = checkpoint(tmp_path)
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError):
        layout(tmp_path)

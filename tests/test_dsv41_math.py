"""CPU-only checks for the tables built once per M6 process or sequence."""

import torch

from mxfp4_infer.dsv41 import _rotations
from verifier.m6_reference import Reference


def test_rotation_tables():
    config = {
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-20,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "rope_scaling": {
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    }
    ref = Reference({"text_config": config}, {})
    tables = torch.from_numpy(_rotations(config, 4096))
    assert tables.shape == (2, 4096, 32, 2) and tables.is_contiguous()
    x = torch.randn((4096, 128), generator=torch.Generator().manual_seed(6103)).bfloat16()
    u, v = x[:, 64:].float().view(4096, 32, 2).unbind(-1)
    for mode in (0, 1):
        cs, sn = tables[mode].unbind(-1)
        for reverse in (False, True):
            sine = -sn if reverse else sn
            tail = torch.stack((u * cs - v * sine, v * cs + u * sine), dim=-1)
            expected = ref._rope(x, bool(mode), reverse=reverse)
            assert torch.equal(tail.flatten(1).bfloat16(), expected[:, 64:])

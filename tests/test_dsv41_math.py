"""CPU-only checks for the tables built once per M6 process or sequence."""

import torch

from mxfp4_infer.dsv41 import _rotations, _sqrt_rounding
from verifier.m6_reference import Reference


def test_host_sqrt_rounding():
    # Sample the whole normal exponent range, including exact powers of two.
    bits = torch.randint(
        1 << 23, 255 << 23, (32768,), generator=torch.Generator().manual_seed(6102)
    ).int()
    bits[:254] = torch.arange(1, 255, dtype=torch.int32) << 23
    x = bits.view(torch.float32)
    packed = torch.from_numpy(_sqrt_rounding())
    assert packed.shape == (1 << 22,)
    index = (bits - (127 << 23)) & 0xFFFFFF
    code = (packed[index >> 2].int() >> (2 * (index & 3))) & 3
    assert not (code == 2).any()
    corrected = x.double().sqrt().float().view(torch.int32) + ((code ^ 2) - 2)
    assert torch.equal(corrected, x.sqrt().view(torch.int32))
    for n in (1, 4, 8, 13, 16, 52, 384, 512):
        # Include the four Engram streams for single-token decode.
        assert torch.equal(corrected[512:512+n], x[512:512+n].sqrt().view(torch.int32))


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

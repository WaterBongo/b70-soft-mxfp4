"""Inference on prepacked, GPU-resident OCP MXFP4 weights (low nibble first)."""
from typing import NamedTuple
import torch
from . import _decode, _prefill, _int8


class Packed(NamedTuple):
    words: torch.Tensor   # uint8 [N/16, K/32, 16, 16]
    scales: torch.Tensor  # uint8 [N/16, K/32, 16]


def repack_mxfp4(qweights: torch.Tensor, scales: torch.Tensor) -> Packed:
    """Reorder once at load time. Preserve both zeros and every E8M0 byte."""
    if qweights.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("expected uint8 weights and E8M0 scales")
    if qweights.device != scales.device or qweights.device.type != "xpu":
        raise ValueError("weights and scales must reside on the same XPU")
    n, half = qweights.shape
    if n <= 0 or n % 16 or half <= 0 or half % 16 or scales.shape != (n, half // 16):
        raise ValueError("expected [N,K/2], [N,K/32] with N multiple of 16 and K multiple of 32")
    # Each little-endian word holds k0,k2,k4,k6,k1,k3,k5,k7. Two adjacent
    # 16-bit halves now encode the even/odd nibbles needed by DPAS.
    tiles = (n // 16, half // 16, 16)
    src = qweights.reshape(n // 16, 16, half // 16, 4, 2, 2).transpose(1, 2)
    left, right = src.unbind(-1)
    w = torch.empty((*tiles, 4, 2, 2), device=qweights.device, dtype=torch.uint8)
    w[..., 0, :] = (left & 15) | (right << 4)
    w[..., 1, :] = (left >> 4) | (right & 240)
    s = scales.reshape(n // 16, 16, half // 16).transpose(1, 2)
    return Packed(w.view(*tiles, 16), s.clone(memory_format=torch.contiguous_format))


repack_mxfp4_xpu = repack_mxfp4


def gemm_w4a16(a: torch.Tensor, packed: Packed, *,
               out: torch.Tensor | None = None) -> torch.Tensor:
    """Return BF16 or FP16 on the current XPU stream, accumulating in FP32."""
    op = _decode if a.size(0) <= 16 else _prefill
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a tensor")
        op.gemm_out(a, packed.words, packed.scales, out)
        return out
    return op.gemm(a, packed.words, packed.scales)


def gemm_w4a8(a: torch.Tensor, packed: Packed) -> torch.Tensor:
    """Return FP32 for signed INT8 activations with unit activation scale."""
    return _int8.gemm(a, packed.words, packed.scales)


def gemm(a: torch.Tensor, packed: Packed) -> torch.Tensor:
    """Select by activation dtype and batch size without requantizing inputs."""
    return gemm_w4a8(a, packed) if a.dtype == torch.int8 else gemm_w4a16(a, packed)

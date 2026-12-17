"""Resident E4M3FN attention weights with one E8M0 byte per 32 values."""
from typing import NamedTuple

import torch

from . import _mxfp8


class Packed8(NamedTuple):
    words: torch.Tensor   # uint8 [N/16, K/32, 16, 32]
    scales: torch.Tensor  # uint8 [N/16, K/32, 16]


def repack_mxfp8(w: torch.Tensor, s: torch.Tensor) -> Packed8:
    """Permute native CPU weight bytes into DPAS order and upload to XPU 0."""
    if (w.dtype != torch.float8_e4m3fn or s.dtype != torch.uint8 or w.ndim != 2
            or w.device.type != "cpu" or s.device.type != "cpu"):
        raise ValueError("expected CPU E4M3FN matrix and E8M0 scale bytes")
    n, k = w.shape
    if min(n, k) <= 0 or n % 16 or k % 32 or s.shape != (n, k // 32):
        raise ValueError("expected MXFP8 [N,K], [N,K/32], N multiple of 16, K multiple of 32")
    raw = w.view(torch.uint8)
    if (raw.numpy() & 127).max() == 127:
        raise ValueError("NaN E4M3FN weight")
    # Ensure 2^-9 times the scale is normal in BF16 and 448 times it
    # is finite. The pinned checkpoint uses exponents 109 through 119.
    if s.numpy().min() < 10 or s.numpy().max() > 246:
        raise ValueError("expected E8M0 in 10..246 for exact BF16 unpack")
    # Within each dword pair consecutive k values across the two halfwords.
    words = raw.reshape(n // 16, 16, k // 32, 8, 2, 2).permute(0, 2, 1, 3, 5, 4)
    scales = s.reshape(n // 16, 16, k // 32).transpose(1, 2)
    return Packed8(words.contiguous().view(n // 16, k // 32, 16, 32).to("xpu:0"),
                   scales.contiguous().to("xpu:0"))


def gemm_w8a16(x: torch.Tensor, packed: Packed8) -> torch.Tensor:
    """Project BF16 [...,K] activations on their current in-order XPU queue."""
    w, s = packed
    if (x.device != torch.device("xpu:0") or x.device != w.device or x.device != s.device
            or x.dtype != torch.bfloat16 or w.dtype != torch.uint8 or s.dtype != torch.uint8
            or x.ndim < 2 or w.ndim != 4 or not w.is_contiguous() or not s.is_contiguous()
            or x.is_neg() or torch.is_autocast_enabled("xpu")):
        raise ValueError("expected XPU 0 BF16 input and contiguous MXFP8 bytes")
    if not x.numel() or not w.numel():
        raise ValueError("empty GEMM")
    k, n = x.shape[-1], w.shape[0] * 16
    m = x.numel() // k
    if (k % 32 or w.shape[1:] != (k // 32, 16, 32) or s.shape != w.shape[:-1]
            or max(x.numel(), w.numel(), m * n) >= 2**31):
        raise ValueError("incompatible dimensions or 32-bit index overflow")
    x = x.contiguous()
    if x.data_ptr() % 64 or w.data_ptr() % 32:
        raise ValueError("expected 64-byte activation and 32-byte weight alignment")
    out = x.new_empty((*x.shape[:-1], n))
    _mxfp8.run(torch.xpu.current_stream(x.device).sycl_queue,
               x.data_ptr(), w.data_ptr(), s.data_ptr(), out.data_ptr(), m, n, k)
    return out

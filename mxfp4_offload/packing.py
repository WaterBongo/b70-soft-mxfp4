"""Stream OCP MXFP4 checkpoint bytes directly into the pinned MoE host bank."""
from collections.abc import Iterable

import numpy as np
import torch

Matrix = tuple[torch.Tensor, torch.Tensor]


def _pack_matrix(dst: torch.Tensor, matrix: Matrix, n: int, k: int) -> None:
    q, scales = matrix
    for tensor, shape in ((q, (n, k // 2)), (scales, (n, k // 32))):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
            raise TypeError("expected uint8 E2M1 bytes and uint8 E8M0 scales")
        if tensor.device.type != "cpu" or tensor.layout != torch.strided or tensor.shape != shape:
            raise ValueError(f"expected a strided CPU tensor of shape {shape}")

    # Split dimensions without merging strides, also for noncontiguous inputs.
    # Both arrays alias CPU tensor storage. Only one nibble shift needs scratch.
    groups = k // 32
    src = q.view(n // 16, 16, groups, 4, 2, 2).transpose(1, 2).numpy()
    words, exps = dst.split((n * k // 2, n * groups))
    out = words.view(n // 16, groups, 16, 4, 2, 2).numpy()
    # Limit the intermediate to 256 KiB or one 16-row tile for very wide K.
    step = max(1, (256 * 1024) // (2 * k))
    for start in range(0, n // 16, step):
        data = src[start:start + step]
        target = out[start:start + step]
        left, right = data[..., 0], data[..., 1]
        even, odd = target[..., 0, :], target[..., 1, :]
        # In each little-endian word: k0,k2,k4,k6,k1,k3,k5,k7.
        np.bitwise_and(left, 0x0F, out=even)
        even |= right << 4
        np.bitwise_and(right, 0xF0, out=odd)
        odd |= left >> 4
    exps.view(n // 16, groups, 16).copy_(scales.view(n // 16, 16, groups).transpose(1, 2))


def pack_host_bank(experts: Iterable[tuple[Matrix, Matrix]],
                   num_experts: int, h: int, inter: int) -> torch.Tensor:
    """Build the pinned uint8 [E, 3*H*I*17/32] bank consumed by Engine.

    Yield ((q_gate_up, s_gate_up), (q_down, s_down)) in router index order.
    For each [N,K] matrix, provide CPU uint8 [N,K/2] bytes with even K in
    the low nibble and [N,K/32] E8M0 bytes. Gate and up are concatenated
    along N, gate first, giving [2*I,H]. Down is [H,I].

    The source may reuse storage after each yield. Packing allocates only
    the final pinned bank plus bounded CPU temporaries and never stages
    weights on the GPU. Keep the bank immutable while an Engine uses it.
    """
    if any(type(v) is not int or v <= 0 for v in (num_experts, h, inter)) or h % 32 or inter % 32:
        raise ValueError("expected E > 0 and positive multiples of 32 for H and I")
    unit = h * inter // 32 * 17
    bank = torch.empty((num_experts, 3 * unit), device="cpu",
                       dtype=torch.uint8, pin_memory=True)
    source = iter(experts)
    for index in range(num_experts):
        try:
            item = next(source)
        except StopIteration:
            raise ValueError(f"expected {num_experts} experts, received {index}") from None
        gate_up, down = item
        _pack_matrix(bank[index, :2 * unit], gate_up, 2 * inter, h)
        _pack_matrix(bank[index, 2 * unit:], down, h, inter)
        del item, gate_up, down
    end = object()
    if next(source, end) is not end:
        raise ValueError(f"received more than {num_experts} experts")
    return bank

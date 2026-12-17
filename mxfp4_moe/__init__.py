"""Sorted, GPU-resident MXFP4 experts. Plans bind counts, never activations."""
import os

from .schedule import Plan as FusedPlan
from .bucketed import Plan as BucketedPlan

PLANS = {"fused": FusedPlan, "bucketed": BucketedPlan}
DEFAULT = os.environ.get("MXFP4_MOE_BACKEND", "fused")
if DEFAULT not in PLANS:
    raise ValueError("MXFP4_MOE_BACKEND must be fused or bucketed")
FUSED = DEFAULT == "fused"


def prepare(counts, device, *, backend=DEFAULT):
    """Prepare the schedule outside the forward pass for expert-major input."""
    import torch
    counts = tuple(counts)
    device = torch.device(device)
    if device.type != "xpu" or not counts or any(type(c) is not int or c < 0 for c in counts):
        raise ValueError("expected nonnegative expert sizes on XPU")
    if device.index is None:
        device = torch.device("xpu", torch.xpu.current_device())
    if backend not in PLANS:
        raise ValueError("unknown MoE backend")
    with torch.xpu.device(device):
        return PLANS[backend](counts, device)

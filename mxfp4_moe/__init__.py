"""Sorted, GPU-resident MXFP4 experts. Plans bind counts, never activations."""
from .schedule import FUSED, Plan


def prepare(counts, device):
    """Prepare the schedule outside the forward pass for expert-major input."""
    import torch
    counts = tuple(counts)
    device = torch.device(device)
    if device.type != "xpu" or not counts or any(type(c) is not int or c < 0 for c in counts):
        raise ValueError("expected nonnegative expert sizes on XPU")
    if device.index is None:
        device = torch.device("xpu", torch.xpu.current_device())
    with torch.xpu.device(device):
        return Plan(counts, device)

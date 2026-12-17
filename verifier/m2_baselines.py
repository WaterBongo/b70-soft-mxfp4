"""Dense BF16 baselines for a sorted, expert-major MoE layer."""
import torch
import torch.nn.functional as F

from benchmarks.baselines import _prepare


@torch.no_grad()
def dense(backend, x, weights, counts):
    """Bind fixed weights and grouped XPU input storage on the current stream.

    Each call reads the current contents of x, recomputes SwiGLU and returns a
    fresh contiguous [R,H] tensor in grouped order. Routing and combine are
    external. Weight transposes and GEMM setup happen only during preparation.
    """
    if backend not in ("onemkl_bf16", "torch_bf16"):
        raise ValueError("expected onemkl_bf16 or torch_bf16")
    gate_up, down = weights
    rows, hidden = x.shape
    experts, width, inter = down.shape
    if (width != hidden or gate_up.shape != (experts, 2 * inter, hidden)
            or len(counts) != experts or any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) != rows):
        raise ValueError("incompatible grouped activations, expert weights or counts")
    if x.device.type != "xpu" or any(
        t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
        for t in (x, gate_up, down)
    ):
        raise ValueError("expected contiguous BF16 tensors on the same XPU")

    # _prepare binds a fixed input address. Sequential experts on the same
    # in-order stream can reuse one scratch buffer, overwritten on every call.
    stream = torch.xpu.current_stream(x.device)
    scratch = x.new_empty((max(counts, default=0), inter))
    jobs = []
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        first = _prepare(backend, x[start:start + count], gate_up[expert].t().contiguous())
        mid = scratch[:count]
        second = _prepare(backend, mid, down[expert].t().contiguous())
        jobs.append((first, mid, second))
        start += count

    @torch.no_grad()
    def run():
        if torch.xpu.current_stream(x.device) != stream:
            raise RuntimeError("run dense on its preparation stream")
        outputs = []
        for first, mid, second in jobs:
            gate, up = first().chunk(2, dim=1)
            mid.copy_(F.silu(gate.float()) * up.float())
            outputs.append(second())
        return torch.cat(outputs, dim=0) if outputs else torch.empty_like(x)

    return run

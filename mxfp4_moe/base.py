import torch
from . import _native


class Base:
    _launch = staticmethod(_native.run)

    def __init__(self, counts, device):
        self.counts = counts
        self.device = device
        self.m = sum(counts)
        self.stream = torch.xpu.current_stream(device)
        # A scheduler can replace this with its own per-plan scratch.
        self.scratch = torch.empty(1, dtype=torch.int32, device=device)

    def linear(self, x, packed):
        return self._apply(x, packed, False)

    def gate(self, x, packed):
        if not self.fused:
            raise RuntimeError("This schedule provides grouped linear projections only")
        return self._apply(x, packed, True)

    def _apply(self, x, packed, fused):
        w, s = packed
        e = len(self.counts)
        if (x.dtype not in (torch.bfloat16, torch.float16) or x.ndim != 2 or
                x.shape[0] != self.m or x.shape[1] == 0 or x.shape[1] % 32 or
                x.data_ptr() % 64 or w.data_ptr() % 16 or
                w.dtype != torch.uint8 or s.dtype != torch.uint8 or w.ndim != 4 or
                w.shape[0] % e or w.shape[0] == 0 or w.shape[1:] != (x.shape[1] // 32, 16, 16)
                or s.shape != w.shape[:-1] or
                any(t.device != self.device or not t.is_contiguous() for t in (x, w, s))):
            raise ValueError("invalid XPU activations or packed expert layout")
        k = x.shape[1]
        n = (w.shape[0] // e) * 16
        if fused and n % 32:
            raise ValueError("expected equal 16-column gate and up panels")
        if max(self.m * n, self.m * k, w.numel() // 16) >= 2**31:
            raise ValueError("matrix too large for device indices")
        if self.stream != torch.xpu.current_stream(self.device):
            raise RuntimeError("apply the plan on the preparation stream")
        y = torch.empty((self.m, n // 2 if fused else n), device=self.device,
                        dtype=x.dtype if fused else torch.float32)
        if self.m:
            self._launch(self.stream.sycl_queue, x.data_ptr(), w.data_ptr(), s.data_ptr(),
                        y.data_ptr(), self.meta.data_ptr(), self.scratch.data_ptr(),
                        self.m, n, k, self.tiles, self.mode, x.dtype == torch.bfloat16, fused)
        return y

"""Prepare expert-major row tiles once for both grouped projections."""
import torch

from .base import Base
from . import _native

FUSED = False


class Plan(Base):
    fused = FUSED
    _launch = staticmethod(_native.run_bucketed)

    def __init__(self, counts, device):
        super().__init__(counts, device)
        # Group like-size panels together so adjacent workgroups follow the
        # same DPAS path. The original row offset keeps output expert-major.
        buckets = {64: [], 32: [], 16: [], 8: [], 4: [], 1: []}
        start = 0
        for expert, count in enumerate(counts):
            for r in range(0, count, 64):
                valid = min(64, count - r)
                width = next(b for b in reversed(buckets) if valid <= b)
                buckets[width].append((expert, start + r, valid, width))
            start += count
        panels = [panel for bucket in buckets.values() for panel in bucket]
        self.tiles = len(panels)
        # Only the small row buckets are eligible for striped reductions.
        # The launch selects the stripe count using the actual N and K.
        self.mode = 1 if buckets[64] or buckets[32] else 4
        self.meta = torch.tensor(panels, dtype=torch.int32, device=device).view(-1, 4)

"""Prepare expert-major row tiles once for both grouped projections."""
import torch

from .base import Base

FUSED = False


class Plan(Base):
    fused = FUSED

    def __init__(self, counts, device):
        super().__init__(counts, device)
        # Group like-size panels together so adjacent workgroups follow the
        # same DPAS path. The original row offset keeps output expert-major.
        buckets = {32: [], 16: [], 8: [], 4: [], 1: []}
        start = 0
        for expert, count in enumerate(counts):
            for r in range(0, count, 32):
                valid = min(32, count - r)
                width = next(b for b in reversed(buckets) if valid <= b)
                buckets[width].append((expert, start + r, valid, width))
            start += count
        panels = [panel for bucket in buckets.values() for panel in bucket]
        self.tiles = len(panels)
        # Sparse decode uses four K stripes per output tile. Once enough
        # tiles are available, avoid SLM and give each subgroup its own tile.
        self.mode = 4 if self.tiles <= 16 and not buckets[32] else 1
        self.meta = torch.tensor(panels, dtype=torch.int32, device=device).view(-1, 4)

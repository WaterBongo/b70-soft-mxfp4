"""Compact expert-major row tiles shared by the two projections."""
import torch

from .base import Base

FUSED = True


class Plan(Base):
    fused = True

    def __init__(self, counts, device):
        super().__init__(counts, device)
        peak = max(counts)
        self.mode = next((r for r in (1, 4, 8) if peak <= r), 16)
        descriptors = []
        first = 0
        for expert, count in enumerate(counts):
            for start in range(0, count, self.mode):
                live = min(self.mode, count - start)
                descriptors.append((expert, first + start, live))
            first += count
        self.tiles = len(descriptors)
        self.meta = torch.tensor(descriptors, dtype=torch.int32, device=device).reshape(-1, 3)

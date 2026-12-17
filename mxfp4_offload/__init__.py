"""Stream expert rows from a pinned MXFP4 bank with a protected LRU cache."""
from collections import OrderedDict
from functools import lru_cache

import torch

import mxfp4_moe as moe
from mxfp4_xpu import Packed
from ._copy_queue import CopyQueue


@lru_cache(maxsize=None)
def _copy_engine(device):
    # PyTorch borrows the sycl::queue pointer and may retain the stream in
    # allocator records. Keep one native queue alive per device.
    queue = CopyQueue(torch.xpu.current_stream(device).sycl_queue)
    stream = torch.xpu.get_stream_from_external(queue.ptr, device=device)
    return queue, stream


class _Bank:
    """Projection-major byte views of fixed slots within one allocation."""

    def __init__(self, memory, slots, sizes, h, inter):
        self.slots = slots
        pieces = memory.split([slots * size for size in sizes])
        self.rows = list(zip(*(buf.view(slots, size).unbind(0)
                               for buf, size in zip(pieces, sizes))))
        self.gate = Packed(pieces[0].view(slots * 2 * inter // 16, h // 32, 16, 16),
                           pieces[1].view(slots * 2 * inter // 16, h // 32, 16))
        self.down = Packed(pieces[2].view(slots * h // 16, inter // 32, 16, 16),
                           pieces[3].view(slots * h // 16, inter // 32, 16))


class Engine:
    """One inference caller at a time. Keep host bytes immutable until invalidation.

    Only IDs move to the CPU for scheduling. Every projection uses grouped
    XPU DPAS and the caller's current stream. A second stream copies full
    experts into either protected slots or alternating transient windows.
    """

    def __init__(self, host, h, inter, cache_slots=16, chunk=4):
        if (h <= 0 or inter <= 0 or h % 32 or inter % 32 or cache_slots < 0 or chunk < 1
                or host.device.type != "cpu" or host.dtype != torch.uint8 or host.ndim != 2
                or not host.is_contiguous() or not host.is_pinned() or not len(host)):
            raise ValueError("expected pinned expert rows, aligned widths and valid capacities")
        sizes = [h * inter, h * inter // 16, h * inter // 2, h * inter // 32]
        stride = sum(sizes)
        if host.shape[1] != stride:
            raise ValueError("expert row byte count does not match the projection shapes")
        self.h = h
        self.chunk = chunk
        self.host = host
        self._source = list(zip(*(segment.unbind(0) for segment in host.split(sizes, dim=1))))
        self.device = torch.device("xpu", torch.xpu.current_device())
        total = cache_slots + 2 * chunk
        self._memory = torch.empty(total * stride, device=self.device, dtype=torch.uint8)
        caps = [cache_slots, chunk, chunk]
        views = self._memory.split([cap * stride for cap in caps])
        self._banks = [_Bank(buf, cap, sizes, h, inter) for cap, buf in zip(caps, views)]
        self._native, self._copy = _copy_engine(self.device)
        self._memory.record_stream(self._copy)
        # Also orders potential reuse of a cached allocator block on first use.
        self._done = torch.xpu.current_stream(self.device).record_event()
        self._lru = OrderedDict()
        self.misses = 0
        self.profile = False
        self.events = []

    def invalidate(self):
        """Drain host reads before updating the pinned bank, then forget all slots."""
        self._copy.synchronize()
        self._lru.clear()
        self.misses = 0

    def _batches(self, assignments):
        # Reserve every hit before choosing victims. A late hit in this
        # request can never be evicted by an earlier miss. Among simultaneous
        # misses admit the most recently requested experts first.
        lru = self._lru.copy()
        hits = [(e, lru[e]) for e in assignments if e in lru]
        self.misses = len(assignments) - len(hits)
        victims = [e for e in lru if e not in assignments]
        room = self._banks[0].slots - len(lru)
        recent = sorted(assignments, key=lambda e: assignments[e][-1])
        missing = [e for e in reversed(recent) if e not in lru]
        fill = []
        for j, e in enumerate(missing[:room + len(victims)]):
            slot = len(lru) if j < room else lru.pop(victims[j - room])
            lru[e] = slot
            fill.append((e, slot))
        for e in recent:
            if e in lru:
                lru.move_to_end(e)

        batches = [(0, hits, False)] if hits else []
        for j in range(0, len(fill), self.chunk):
            batches.append((0, fill[j:j + self.chunk], True))
        rest = missing[len(fill):]
        for j in range(0, len(rest), self.chunk):
            entries = [(e, slot) for slot, e in enumerate(rest[j:j + self.chunk])]
            batches.append((1 + (j // self.chunk) % 2, entries, True))
        return batches, lru

    def _begin(self, stream):
        if self.profile:
            return stream.record_event(torch.xpu.Event(enable_timing=True))
        return None

    def _finish(self, name, stream, start):
        if start is None:
            return stream.record_event()
        end = stream.record_event(torch.xpu.Event(enable_timing=True))
        self.events.append((name, start, end))
        return end

    def _transfer(self, batch, released):
        index, entries, copy = batch
        if not copy:
            return None
        bank = self._banks[index]
        with torch.xpu.stream(self._copy):
            if index and released[index] is not None:
                self._copy.wait_event(released[index])
            start = self._begin(self._copy)
            for expert, slot in entries:
                for dst, src in zip(bank.rows[slot], self._source[expert]):
                    dst.copy_(src, non_blocking=True)
            return self._finish("copy", self._copy, start)

    @torch.no_grad()
    def __call__(self, x, ids, coeff):
        if (x.ndim != 2 or x.shape[1] != self.h or ids.ndim != 2
                or ids.shape != coeff.shape or ids.shape[0] != x.shape[0]
                or ids.shape[1] == 0 or ids.dtype not in (torch.int32, torch.int64)
                or x.dtype not in (torch.bfloat16, torch.float16)
                or not coeff.is_floating_point()
                or any(t.device != self.device for t in (x, ids, coeff))):
            raise ValueError("invalid expert IDs, activations or routing coefficients")
        stream = torch.xpu.current_stream(self.device)
        # A previous call may have used a different computation stream.
        stream.wait_event(self._done)
        self._memory.record_stream(stream)
        assignments = {}
        for position, expert in enumerate(ids.flatten().cpu().tolist()):
            if not 0 <= expert < len(self.host):
                raise ValueError("expert ID outside the host weight bank")
            assignments.setdefault(expert, []).append(position)
        batches, updated = self._batches(assignments)
        if not batches:
            return x.new_empty(x.shape, dtype=torch.float32)

        # Build all metadata before the asynchronous region. Counts are in
        # physical slot order; other live cache slots have zero work here.
        positions, jobs = [], []
        for index, entries, _ in batches:
            bank = self._banks[index]
            counts = [0] * bank.slots
            first = len(positions)
            for expert, slot in sorted(entries, key=lambda pair: pair[1]):
                rows = assignments[expert]
                counts[slot] = len(rows)
                positions.extend(rows)
            jobs.append((moe.prepare(counts, self.device, backend="fused"), first, len(positions)))

        order = torch.tensor(positions, dtype=torch.long, device=self.device)
        a = x.index_select(0, order // ids.shape[1])
        output = torch.empty(a.shape, device=self.device, dtype=torch.float32)
        self._copy.wait_event(self._done)
        released = [None, None, None]
        ready = self._transfer(batches[0], released)
        for i, (plan, first, end) in enumerate(jobs):
            # Enqueue one batch ahead. A staging window is not overwritten
            # until its last projection finished; cache fills use disjoint slots.
            ahead = self._transfer(batches[i + 1], released) if i + 1 < len(jobs) else None
            if ready is not None:
                stream.wait_event(ready)
            index = batches[i][0]
            bank = self._banks[index]
            start = self._begin(stream)
            z = plan.gate(a[first:end], bank.gate)
            y = plan.linear(z, bank.down)
            output.index_copy_(0, order[first:end], y)
            released[index] = self._finish("compute", stream, start)
            ready = ahead
        self._done = released[batches[-1][0]]
        self._lru = updated
        return (output.view(*ids.shape, self.h) * coeff.float().unsqueeze(-1)).sum(1)

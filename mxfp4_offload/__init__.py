"""Stream expert rows from a pinned MXFP4 bank with a protected LRU cache."""
from collections import OrderedDict
from functools import lru_cache

import torch

from mxfp4_moe.base import Base
from mxfp4_dynamic import resident
from mxfp4_moe.routed import Experts
from mxfp4_xpu import Packed
from ._copy_queue import CopyQueue
from .packing import pack_host_bank


@lru_cache(maxsize=None)
def _copy_engine(device):
    # PyTorch borrows the sycl::queue pointer and may retain the stream in
    # allocator records. Keep one native queue alive per device.
    queue = CopyQueue(torch.xpu.current_stream(device).sycl_queue)
    stream = torch.xpu.get_stream_from_external(queue.ptr, device=device)
    return queue, stream


class _Batch(Base):
    """Address sparse arena slots directly with the installed fused M2 kernels."""
    fused = True

    def __init__(self, device, capacity, entries, rows, order, descriptors):
        counts = [0] * capacity
        for expert, slot in entries:
            counts[slot] = len(rows[expert])
        super().__init__(tuple(counts), device)
        self.mode = next((r for r in (1, 4, 8) if max(counts) <= r), 16)
        self.start = len(order)
        self.offset = len(descriptors)
        for expert, slot in entries:
            first = len(order) - self.start
            order.extend(rows[expert])
            for i in range(0, counts[slot], self.mode):
                descriptors.append((slot, first + i, min(self.mode, counts[slot] - i)))
        self.tiles = len(descriptors) - self.offset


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
        cache = self._banks[0]
        self._resident = Experts(cache_slots, h, inter, cache.gate, cache.down)
        self._native, self._copy = _copy_engine(self.device)
        self._memory.record_stream(self._copy)
        # Also orders potential reuse of a cached allocator block on first use.
        self._done = torch.xpu.current_stream(self.device).record_event()
        self._failed = False
        self._lru = OrderedDict()
        self.misses = 0
        self.profile = False
        self.events = []

    def invalidate(self):
        """Drain host reads before updating the pinned bank, then forget all slots."""
        self._done.synchronize()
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
        live = ids.flatten().cpu().tolist()
        for position, expert in enumerate(live):
            if not 0 <= expert < len(self.host):
                raise ValueError("expert ID outside the host weight bank")
            assignments.setdefault(expert, []).append(position)
        batches, updated = self._batches(assignments)
        if not batches:
            return x.new_empty(x.shape, dtype=torch.float32)

        # An interrupted submission may already have overwritten a cache
        # slot. Invalidate before reuse, even if the failure was a host OOM.
        if self._failed:
            raise RuntimeError("previous upload failed, recreate this engine")
        self._failed = True
        try:
            result = self._run(x.resolve_neg(), ids, coeff.resolve_neg(), stream,
                               live, assignments, batches, updated)
        except BaseException:
            self._lru.clear()
            self.misses = 0
            stream.synchronize()
            self._copy.synchronize()
            self._failed = False
            raise
        self._lru = updated
        self._failed = False
        return result

    def _run(self, x, ids, coeff, stream, live, assignments, batches, updated):
        # Host scheduling still needs the live IDs. A hit-only top-8 call
        # needs just one small slot map, no new grouped plans or scatter.
        if (not self.misses and ids.size(1) == 8 and len(x) <= 1024
                and self._resident.count <= 1024 and x.is_contiguous()
                and not x.data_ptr() % 64 and 8*len(x)*max(self.h, self._resident.inter) < 2**31):
            slots = torch.tensor([updated[e] for e in live], dtype=torch.long,
                                 pin_memory=True).view_as(ids).to(self.device, non_blocking=True)
            start = self._begin(stream)
            result = resident(x, slots, coeff.float().contiguous(), self._resident)
            self._done = self._finish("compute", stream, start)
            return result

        # The synchronous ID read already waited for the previous reader.
        # With at most two batches, routing copies queued behind both
        # weight transfers can serialize all compute. Submit the small
        # metadata first in that case. Longer pipelines can hide much of
        # the CPU planning work by starting both windows immediately.
        released = [None, None, None]
        ready = []
        if len(batches) > 2:
            ready = [self._transfer(batch, released) for batch in batches[:2]]
        positions, descriptors = [], []
        jobs = [_Batch(self.device, self._banks[index].slots, entries,
                       assignments, positions, descriptors)
                for index, entries, _ in batches]
        order = torch.tensor(positions, dtype=torch.long, pin_memory=True).to(
            self.device, non_blocking=True)
        table = torch.tensor(descriptors, dtype=torch.int32, pin_memory=True).to(
            self.device, non_blocking=True)
        if not ready:
            ready = [self._transfer(batch, released) for batch in batches]
        a = x.index_select(0, order // ids.shape[1])
        output = torch.empty(a.shape, device=self.device, dtype=torch.float32)
        for i, plan in enumerate(jobs):
            first, end = plan.start, plan.start + plan.m
            plan.meta = table.narrow(0, plan.offset, plan.tiles)
            if ready[i] is not None:
                stream.wait_event(ready[i])
            index = batches[i][0]
            bank = self._banks[index]
            start = self._begin(stream)
            z = plan.gate(a[first:end], bank.gate)
            y = plan.linear(z, bank.down)
            output.index_copy_(0, order[first:end], y)
            released[index] = self._finish("compute", stream, start)
            if i + 2 < len(batches):
                ready.append(self._transfer(batches[i+2], released))
        self._done = released[batches[-1][0]]
        return (output.view(*ids.shape, self.h) * coeff.float().unsqueeze(-1)).sum(1)

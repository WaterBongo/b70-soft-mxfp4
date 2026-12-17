"""XPU-resident Qwen3-30B-A3B decode. Scratch belongs to one model stream."""
import weakref

import torch
from . import _native

DEVICE = torch.device("xpu:0")
V, H = 151936, 2048
HEAD = (V // 16, H // 16, 16, 16)
BF = torch.bfloat16


def _check(t, shape, dtype=BF, align=64):
    if (t.device != DEVICE or t.shape != shape or t.dtype != dtype or t.is_neg()
            or not t.is_contiguous() or t.data_ptr() % align):
        raise ValueError(f"expected aligned {dtype} XPU tensor with shape {shape}")
    return t.data_ptr()


def pack_head(w):
    """One load-time BF16 permutation, preserving every weight bit."""
    _check(w, (V, H))
    return w.view(V // 16, 16, H // 16, 16).transpose(1, 2).contiguous()


def head(x, packed_head):
    """Project prefill rows with the decode path's exact BF16 vocabulary GEMM."""
    if x.ndim < 1 or x.size(-1) != H or not 1 <= x.numel() // H <= 512:
        raise ValueError("expected 1..512 rows of width 2048")
    _check(x, x.shape)
    _check(packed_head, HEAD)
    y = x.new_empty((*x.shape[:-1], V))
    _native.head(torch.xpu.current_stream(DEVICE).sycl_queue, x.data_ptr(),
                 packed_head.data_ptr(), y.data_ptr(), x.numel() // H)
    return y


class NativeDecode:
    """Capture pointers only after KV allocation. Rebuild for every allocation.

    The owner advances or rewinds its own logical position. One step consumes
    one token per sequence or a single sequence of up to nine speculative IDs.
    All inputs must use the construction stream and in-vocabulary token IDs.
    """
    def __init__(self, model):
        model._check_stream()
        b, c = self.batch, self.capacity = model.batch, model.capacity
        if (not 1 <= b <= 16 or not 1 <= c <= model.config["max_position_embeddings"]
                or len(model.layers) != 48):
            raise ValueError("expected 48 allocated Qwen3 layers and batch 1..16")
        self._model = weakref.ref(model)
        self._owners = []

        def keep(t, shape, dtype=BF):
            address = _check(t, shape, dtype)
            self._owners.append(t)
            return address

        def packed(pair, n, k, width):
            w, s = pair
            tiles = (n // 16, k // 32, 16)
            return keep(w, (*tiles, width), torch.uint8), keep(s, tiles, torch.uint8)

        weights = (keep(model.embed, (V, H)), keep(model.lm_head, HEAD),
                   keep(model.final_norm, (H,)), keep(model.rope[0], (1, c, 128)),
                   keep(model.rope[1], (1, c, 128)))
        layers = []
        for layer in model.layers:
            bank = layer.bank
            if (not layer.fused or layer.engine is not None or bank is None
                    or bank[:3] != (128, H, 768)):
                raise ValueError("expected resident top-8 MXFP4 experts")
            layers.append((
                keep(layer.pre, (H,)), keep(layer.post, (H,)), keep(layer.qnorm, (128,)),
                keep(layer.knorm, (128,)), keep(layer.router, (128, H)),
                *packed(layer.qkv, 5120, H, 32), *packed(layer.o, H, 4096, 32),
                *packed(bank.gate_up, 128 * 1536, H, 16), *packed(bank.down, 128 * H, 768, 16),
                keep(layer.keys, (b, 4, c, 128)), keep(layer.values, (b, 4, c, 128)),
            ))

        # The vector follows Plan::scratch. Each buffer is reused in stream
        # order, and public results never alias the next step's workspace.
        rows = 9 if b == 1 else b
        self._routes = torch.empty(48 * rows * 8, device=DEVICE, dtype=torch.long)
        self._rows = self.last_tile = 0

        def buf(count, dtype=BF):
            return keep(torch.empty(count, device=DEVICE, dtype=dtype), (count,), dtype)

        scratch = (
            buf(rows * H), buf(rows * H), buf(rows * 5120),
            buf(rows * 4096), buf(rows * 4096), buf(rows * 32 * 16 * 130, torch.float32),
            buf(rows * H), buf(rows * 128), self._routes.data_ptr(), buf(rows * 8, torch.float32),
            buf(1 + 32 * rows, torch.int32), buf(rows * 8 * H), buf(rows * 8 * 768),
            buf(rows * 8 * H, torch.float32), buf(rows * H, torch.float32),
            buf(rows * V), buf(rows * 128, torch.int32),
        )
        self._plan = _native.Plan(weights, layers, scratch, b, c, model.config["rms_norm_eps"])

    @property
    def last_routes(self):
        """View of the last dispatch. Clone before submitting another step."""
        if not self._rows:
            raise RuntimeError("no native step yet")
        return self._routes[:48 * self._rows * 8].view(48, self._rows, 8)

    def forward(self, ids, all_logits=False, *, greedy=False):
        model = self._model()
        if model is None or model.native is not self:
            raise RuntimeError("expired native decode plan")
        model._check_stream()
        if ids.ndim != 2 or not 1 <= ids.size(1) <= (9 if self.batch == 1 else 1):
            raise ValueError("expected a decode token or speculative chunk")
        n = ids.size(1)
        pos = model.position
        if not 0 <= pos <= self.capacity - n:
            raise ValueError("KV capacity exceeded")
        ids = ids.contiguous()
        _check(ids, (self.batch, n), torch.long, align=8)
        if greedy:
            result = torch.empty_like(ids, memory_format=torch.contiguous_format)
        else:
            shape = (*ids.shape, V) if all_logits else (self.batch, V)
            result = torch.empty(shape, device=DEVICE, dtype=torch.float32)
        self.last_tile = self._plan.step(model.stream.sycl_queue, ids.data_ptr(), result.data_ptr(),
                                         n, pos, all_logits, greedy)
        self._rows = self.batch * n
        return result

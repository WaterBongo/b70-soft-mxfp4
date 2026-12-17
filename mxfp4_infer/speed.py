"""M5 resident Qwen3. Keep E4M3FN bytes and one E8M0 byte per 32 weights."""
import torch

from .model import Layer, Model
from .mxfp8 import gemm_w8a16, repack_mxfp8
from .native import NativeDecode, head, pack_head


class SpeedLayer(Layer):
    def _load_attention(self, loader, attn, fused):
        c = loader.config
        if (not fused or (self.h, self.d, self.nq, self.nkv) != (2048, 128, 32, 4)
                or c["num_experts"] != 128 or c["moe_intermediate_size"] != 768
                or c["num_hidden_layers"] != 48 or c["vocab_size"] != 151936):
            raise ValueError("native decode requires the 48-layer Qwen3-30B-A3B geometry")
        self.fused = True
        self.queue = torch.xpu.current_stream(self.pre.device).sycl_queue

        def projection(letter, n, k):
            name = attn + letter + "_proj"
            w = loader._cpu(name + ".weight")
            if w.dtype != torch.float8_e4m3fn or w.shape != (n, k):
                raise ValueError(f"expected E4M3FN [{n},{k}] at {name}")
            return w, loader._scales(name, n, k, 8)

        parts = [projection(letter, n, 2048) for letter, n in zip("qkv", (4096, 512, 512))]
        self.qkv = repack_mxfp8(*(torch.cat(group) for group in zip(*parts)))
        self.o = repack_mxfp8(*projection("o", 2048, 4096))

    def _project_qkv(self, x):
        return gemm_w8a16(x.contiguous(), self.qkv)

    def _project_o(self, x):
        return gemm_w8a16(x.contiguous(), self.o)


class SpeedModel(Model):
    """Use one native call for each greedy step or grouped verification.

    Larger prompt segments reuse the resident layer implementation with
    MXFP8 projections. No expanded attention weights are kept for prefill.
    """
    layer_type = SpeedLayer

    @torch.inference_mode()
    def __init__(self, path):
        super().__init__(path, variant="fused")
        self.lm_head = pack_head(self.lm_head)
        self.native = None

    @torch.inference_mode()
    def allocate(self, batch, capacity):
        self._check_stream()
        if (type(batch) is not int or type(capacity) is not int or not 1 <= batch <= 16
                or not 1 <= capacity <= self.config["max_position_embeddings"]):
            raise ValueError("invalid native batch or KV capacity")
        # Release the address table and its strong references to old KV tensors.
        self.native = None
        super().allocate(batch, capacity)
        self.native = NativeDecode(self)

    def _project_head(self, x):
        return head(x.contiguous(), self.lm_head).float()

    def _validate(self, ids):
        self._check_stream()
        if (self.native is None or ids.ndim != 2 or len(ids) != self.batch
                or ids.dtype != torch.long or ids.device != self.device
                or not 0 < ids.size(1) <= self.capacity - self.position):
            raise ValueError("expected int64 XPU IDs [batch, tokens] within the allocated KV")
        return ids.size(1)

    @torch.inference_mode()
    def predict(self, ids):
        """Return device argmax IDs for every input, preserving earliest ties."""
        s = self._validate(ids)
        if s != 1 and (self.batch != 1 or s > 9):
            raise ValueError("predict supports one token per row or one sequence of 1..9")
        result = self.native.forward(ids.contiguous(), all_logits=True, greedy=True)
        self.position += s
        return result

    @torch.inference_mode()
    def forward(self, ids, *, all_logits=False):
        s = self._validate(ids)
        if s == 1 or (self.batch == 1 and s <= 9):
            result = self.native.forward(ids.contiguous(), all_logits=all_logits)
            self.position += s
            return result
        # Bound prompt workspace independently of context and batch size.
        parts = []
        for block in ids.split(512 // self.batch, 1):
            result = super().forward(block.contiguous(), all_logits=all_logits)
            if all_logits:
                parts.append(result)
        return torch.cat(parts, 1) if len(parts) > 1 else result

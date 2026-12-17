"""Load compressed-tensors MX weights for weight-only inference on XPU 0."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

import mxfp4_xpu as mx
from mxfp4_moe.routed import Experts


_DEVICE = torch.device("xpu:0")
_FORMATS = {"mxfp4-pack-quantized": 4, "mxfp8-quantized": 8}


class Loader:
    """Read CPU safetensors views on demand without retaining expanded weights.

    Prefixes omit the final .weight or .weight_packed. The caller owns the
    returned weights. Activations stay in BF16 regardless of calibration
    settings for dynamic input quantization in the checkpoint.
    """

    def __init__(self, root: Path):
        root = Path(root)
        self.config = json.loads((root / "config.json").read_text())
        quant = self.config.get("quantization_config", {})
        groups = quant.get("config_groups")
        if (quant.get("quant_method") != "compressed-tensors" or not groups
                or quant.get("quantization_status") != "compressed"
                or quant.get("kv_cache_scheme") is not None):
            raise ValueError("expected compressed-tensors MX weights without KV quantization")
        self.targets = {}
        self.ignore = set(quant.get("ignore") or [])
        for group in groups.values():
            w = group["weights"]
            bits = _FORMATS.get(group.get("format", quant.get("format")))
            if (bits is None or w["num_bits"] != bits or w["type"] != "float"
                    or w["strategy"] != "group" or w["group_size"] != 32
                    or w["scale_dtype"] != "torch.uint8" or not w["symmetric"]
                    or w.get("dynamic") or w.get("actorder") or w.get("block_structure")):
                raise ValueError("expected symmetric MXFP4 or MXFP8 with E8M0 per 32 weights")
            for target in group["targets"]:
                if target.startswith("re:") or self.targets.setdefault(target, bits) != bits:
                    raise ValueError(f"unsupported or ambiguous target {target}")

        index = root / "model.safetensors.index.json"
        if index.exists():
            self.index = json.loads(index.read_text())["weight_map"]
            self.files = {}
            for shard in set(self.index.values()):
                if Path(shard).name != shard:
                    raise ValueError(f"invalid checkpoint shard {shard}")
                self.files[shard] = safe_open(root / shard, framework="pt", device="cpu")
        else:
            shard = "model.safetensors"
            f = safe_open(root / shard, framework="pt", device="cpu")
            self.files = {shard: f}
            self.index = dict.fromkeys(f.keys(), shard)

    def _cpu(self, name):
        return self.files[self.index[name]].get_tensor(name)

    def _scales(self, prefix, n, k, bits):
        if (self.targets.get(prefix, self.targets.get("Linear")) != bits
                or prefix in self.ignore or n <= 0 or k <= 0 or k % 32
                or prefix + ".weight_global_scale" in self.index
                or prefix + ".weight_zero_point" in self.index):
            raise ValueError(f"incompatible MXFP{bits} matrix {prefix}")
        s = self._cpu(prefix + ".weight_scale")
        if s.dtype != torch.uint8 or s.shape != (n, k // 32) or s.numpy().max() == 255:
            raise ValueError(f"invalid or NaN E8M0 scale in {prefix}")
        return s

    def weight(self, prefix: str) -> torch.Tensor:
        """Materialize a BF16 vector or matrix, expanding MXFP8 once on load."""
        w = self._cpu(prefix + ".weight")
        if w.dtype == torch.bfloat16:
            if (w.ndim not in (1, 2) or not w.numel() or prefix + ".weight_scale" in self.index
                    or prefix in self.targets and prefix not in self.ignore):
                raise ValueError(f"unexpected BF16 tensor {prefix}")
            return w.to(_DEVICE)
        if w.dtype != torch.float8_e4m3fn or w.ndim != 2:
            raise ValueError(f"expected BF16 or E4M3FN at {prefix}")
        n, k = w.shape
        s = self._scales(prefix, n, k, 8)
        # Convert E4M3FN on the host to avoid requiring XPU FP8 support.
        x = w.float().to(_DEVICE).view(n, k // 32, 32)
        scale = torch.exp2(s.to(_DEVICE).float() - 127)
        return x.mul_(scale.unsqueeze(-1)).view(n, k).bfloat16()

    def _raw(self, prefix, shape=None):
        q = self._cpu(prefix + ".weight_packed")
        if q.dtype != torch.uint8 or q.ndim != 2 or q.size(0) % 16:
            raise ValueError(f"expected packed E2M1 bytes in {prefix}")
        n, k = q.size(0), 2 * q.size(1)
        if shape is not None and (n, k) != shape:
            raise ValueError(f"expected unpacked shape {shape} at {prefix}")
        return q, self._scales(prefix, n, k, 4)

    def packed(self, prefix: str) -> mx.Packed:
        """Pack a dense MXFP4 linear for mxfp4_xpu.gemm_w4a16."""
        q, s = self._raw(prefix)
        return mx.repack_mxfp4(q.to(_DEVICE), s.to(_DEVICE))

    def experts(self, layer_index: int, offload: bool = False) -> Experts | torch.Tensor:
        """Repack eight experts at a time. Pinned output rows follow Engine's ABI."""
        c = self.config
        e, h, i = c["num_experts"], c["hidden_size"], c["moe_intermediate_size"]
        if (not 0 <= layer_index < c["num_hidden_layers"] or min(e, h, i) <= 0
                or h % 32 or i % 32):
            raise ValueError("invalid layer index or expert dimensions")

        def allocate(n, k):
            tiles = (e * n // 16, k // 32, 16)
            return mx.Packed(torch.empty((*tiles, 16), dtype=torch.uint8, device=_DEVICE),
                             torch.empty(tiles, dtype=torch.uint8, device=_DEVICE))

        if offload:
            host = torch.empty((e, 3 * h * i // 32 * 17), dtype=torch.uint8,
                               pin_memory=True, device="cpu")
        else:
            resident = Experts(e, h, i, allocate(2*i, h), allocate(h, i))

        def repack(pairs):
            q, s = (torch.cat(part, dim=0).to(_DEVICE) for part in zip(*pairs))
            return mx.repack_mxfp4(q, s)

        root = f"model.layers.{layer_index}.mlp.experts"
        for start in range(0, e, 8):
            end = min(e, start + 8)
            names = [f"{root}.{j}" for j in range(start, end)]
            gu = repack([self._raw(f"{name}.{proj}_proj", (i, h))
                         for name in names for proj in ("gate", "up")])
            down = repack([self._raw(name + ".down_proj", (h, i)) for name in names])
            if offload:
                rows = torch.cat([part.view(end - start, -1) for part in (*gu, *down)], dim=1)
                host[start:end].copy_(rows)
            else:
                for dst, src, n in ((resident.gate_up, gu, 2*i), (resident.down, down, h)):
                    for bank, block in zip(dst, src):
                        bank[start*n//16:end*n//16].copy_(block)
        return host if offload else resident

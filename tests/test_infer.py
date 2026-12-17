"""Mixed-tensor formats and inference invariants beyond the frozen M3 gates."""
import json

import pytest
import torch
from safetensors.torch import save_file

from mxfp4_infer.model import Linear, Model
from mxfp4_infer.loader import Loader
from mxfp4_infer.__main__ import DEFAULT_MODEL
from verifier.mxfp4_verifier import dequant_mxfp4_fp32


def tiny_loader(folder, code=127, group=32):
    def spec(bits, target, fmt):
        return {"targets": [target], "format": fmt,
                "weights": {"num_bits": bits, "type": "float", "symmetric": True,
                            "strategy": "group", "group_size": group, "scale_dtype": "torch.uint8"}}
    quant = dict(quant_method="compressed-tensors", quantization_status="compressed",
                 config_groups={"a": spec(4, "a", "mxfp4-pack-quantized"),
                                "b": spec(8, "b", "mxfp8-quantized")})
    (folder / "config.json").write_text(json.dumps(dict(quantization_config=quant)))
    save_file({"a.weight_packed": torch.arange(256, dtype=torch.uint8).view(16, 16),
               "a.weight_scale": torch.full((16, 1), code, dtype=torch.uint8),
               "b.weight": torch.ones(16, 64).to(torch.float8_e4m3fn),
               "b.weight_scale": torch.tensor([126, 129], dtype=torch.uint8).repeat(16, 1),
               "norm.weight": torch.ones(32, dtype=torch.bfloat16)},
              folder / "model.safetensors")
    return Loader(folder)


def test_ct_dense_dispatch_and_scales(tmp_path):
    src = tiny_loader(tmp_path)
    assert src.weight("norm").device.type == "xpu"
    b = src.weight("b").cpu()
    assert b.dtype == torch.bfloat16
    assert (b[:, :32] == .5).all() and (b[:, 32:] == 4).all()
    a = Linear(src, "a")
    assert a.packed
    w = dequant_mxfp4_fp32(src._cpu("a.weight_packed"), src._cpu("a.weight_scale"))
    for length in (1, 17):
        x = torch.ones((1, length, 32), dtype=torch.bfloat16, device="xpu")
        torch.testing.assert_close(a(x).cpu(), (x.cpu().float() @ w.T).bfloat16())


def test_bad_format(tmp_path):
    with pytest.raises(ValueError):
        tiny_loader(tmp_path, group=64)
    bad = tiny_loader(tmp_path, code=255)
    with pytest.raises(ValueError):
        bad.packed("a")


@pytest.mark.skipif(not (DEFAULT_MODEL / "config.json").is_file(), reason="requires M3 checkpoint")
@torch.inference_mode()
def test_real_cache_rewind_and_lifetime():
    model = Model(DEFAULT_MODEL)
    model.allocate(1, 8)
    ids = torch.tensor([[151644, 872, 198, 9707]], device="xpu")
    ptrs = [(l.keys.data_ptr(), l.values.data_ptr()) for l in model.layers]
    y = model.forward(ids)
    snap = y.clone()
    model.forward(ids)
    assert model.position == 8
    with pytest.raises(ValueError):
        model.forward(ids)
    assert model.position == 8
    model.reset()
    with pytest.raises(ValueError):
        model.forward(ids.int())
    with torch.xpu.stream(torch.xpu.Stream()), pytest.raises(RuntimeError):
        model.forward(ids)
    with torch.autocast(device_type="xpu", dtype=torch.bfloat16), pytest.raises(ValueError):
        model.forward(ids)
    assert model.position == 0
    for layer in model.layers:
        layer.keys.fill_(float("nan"))
        layer.values.fill_(float("nan"))
    again = model.forward(ids)
    torch.xpu.synchronize()
    assert torch.isfinite(again).all()
    assert ptrs == [(l.keys.data_ptr(), l.values.data_ptr()) for l in model.layers]
    assert y.data_ptr() != again.data_ptr()
    torch.testing.assert_close(y, snap, rtol=0, atol=0)
    assert torch.nn.functional.cosine_similarity(y, again).item() > .9999

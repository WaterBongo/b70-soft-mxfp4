import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

n = 1024 * 1024
x = torch.randn(n, device="xpu", dtype=torch.float16)
y = torch.randn(n, device="xpu", dtype=torch.float16)
out = torch.empty_like(x)
grid = (triton.cdiv(n, 1024),)
add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
torch.xpu.synchronize()
torch.testing.assert_close(out, x + y)
print(f"[TRITON-XPU {triton.__version__}] add_kernel on {n} fp16 elements: PASS")

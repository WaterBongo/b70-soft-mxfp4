ZE_ENABLE_TRACING_LAYER=1 python -u - <<'PY'
import torch, ctypes, secrets
from mxfp4_infer.mxfp8 import *
seed = secrets.randbits(31); print("seed",seed); torch.manual_seed(seed)
a=ctypes.CDLL('/home/gato/b70-mxfp4/build/spills.so')
x=torch.randn(512,2048,dtype=torch.bfloat16)
w=torch.randint(0,254,(5120,2048),dtype=torch.uint8)
w += (w>=127).byte()
w=w.view(torch.float8_e4m3fn)
s=torch.randint(109,120,(5120,64),dtype=torch.uint8)
p=repack_mxfp8(w,s)
ref = (x.float() @ (w.float().view(5120,64,32)*torch.exp2(s.float().unsqueeze(-1)-127)).reshape(5120,2048).T).bfloat16()
y=x.to('xpu')
assert not a.start()
rows=[1,2,4,5,8,9,16,17,128,512]
results=[gemm_w8a16(y[:m],p) for m in rows]
torch.xpu.synchronize()
assert not a.stop()
for m,r in zip(rows,results):
 err=(r.cpu().float()-ref[:m].float())
 print(m,err.abs().max().item(), (err.norm()/ref[:m].float().norm()).item(),torch.equal(r[0], results[0][0]))
PY

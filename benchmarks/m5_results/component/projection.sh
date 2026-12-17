python -u - <<'PY'
import time, statistics, secrets, torch
from pathlib import Path
from mxfp4_infer.loader import Loader
from mxfp4_infer.mxfp8 import repack_mxfp8,_mxfp8
seed=secrets.randbits(31);print("seed",seed); torch.manual_seed(seed)
src=Loader(next(Path('models').glob('Qwen*')))
for typ in ['qkv','o']:
 names=[['model.layers.%d.self_attn.%s_proj'%(i,ch) for ch in typ] for i in range(16)]
 raw=lambda keys,suffix:torch.cat([src._cpu(key+suffix).view(torch.uint8) for key in keys])
 data=[repack_mxfp8(raw(keys,'.weight').view(torch.float8_e4m3fn),raw(keys,'.weight_scale')) for keys in names]
 plain=[torch.cat([src.weight(key) for key in keys]) for keys in names]
 n,k=plain[0].shape
 for m in [1,4,8,9,16,128,512]:
    x=torch.randn(m,k,device='xpu',dtype=torch.bfloat16)
    y=torch.empty(m,n,device='xpu',dtype=torch.bfloat16)
    q=torch.xpu.current_stream().sycl_queue
    args=[(q,x.data_ptr(),w.data_ptr(),s.data_ptr(),y.data_ptr(),m,n,k) for w,s in data]
    def run(mode):
        if mode=='mx':
           for arg in args: _mxfp8.run(*arg)
        else:
           for w in plain: torch.nn.functional.linear(x,w)
    def measure(mode):
        run(mode); torch.xpu.synchronize()
        vals=[]
        for _ in range(7):
           t=time.perf_counter_ns()
           run(mode)
           torch.xpu.synchronize()
           vals.append((time.perf_counter_ns()-t)/len(args)/1e3)
        return statistics.median(vals)
    us=measure('mx')
    base=measure('base')
    err=(y.float()-torch.nn.functional.linear(x,plain[-1]).float()).norm()/y.float().norm()
    print('%s m=%3d mx %.3f us vs BF16 %.3f us %.1f GB/s rel %.6f'%(typ,m,us,base,n*k*(33/32)/us/1e3,err.item()))
PY

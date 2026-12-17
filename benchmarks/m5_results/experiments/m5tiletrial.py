from pathlib import Path
from statistics import median
from time import perf_counter
import torch, secrets, os
from mxfp4_infer.loader import Loader
from mxfp4_dynamic import _dynamic
from scripts.m3_diagnostics import trace

class Probe:
    layers = []
    def __init__(self, fn):
        self.forward = lambda _: fn()
@torch.inference_mode()
def main():
    seed = secrets.randbits(31)
    print('seed',seed,flush=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    loader = Loader(next(Path('models').glob('Qwen*')))
    e, h, i, gu, down = loader.experts(0)
    q = torch.xpu.current_stream().sycl_queue
    for b in (2,4,5,8,9,16):
        x = torch.randn((b,h),dtype=torch.bfloat16,device='xpu')
        bias = torch.randn(128,device='xpu')
        noise = torch.randn(b,128,device='xpu')
        p,ids = (noise+bias*.55).softmax(-1).topk(8)
        coeff = (p/p.sum(-1,keepdim=True)).bfloat16().float()
        cap = b*8
        meta = x.new_empty((1+4*cap,),dtype=torch.int32)
        a = x.new_empty((b*8,h))
        z = x.new_empty((b*8,i))
        d = x.new_empty((b*8,h),dtype=torch.float32)
        y = x.new_empty((b,h),dtype=torch.float32)
        args = [t.data_ptr() for t in (x,ids,coeff,*gu,*down,meta,a,z,d,y)]
        for match in ((True,False) if b == 8 else (b < 16,)):
            def run(tile):
                _dynamic.run(q,*args,b,e,h,i,cap,tile,True,match)
                return y
            actual = run(8 if b<=8 else 16).clone()
            res = {}
            for tile in (4,8,16):
                torch.testing.assert_close(run(tile),actual,rtol=0,atol=0)
                if os.getenv('ZE_ENABLE_TRACING_LAYER'):
                    _, stats = trace(Probe(lambda: run(tile)),ids)
                    assert stats['kernels'] >= 5 and not stats['max_spill'], stats
                else:
                    tm = []
                    for rep in range(6):
                        torch.xpu.synchronize()
                        t = perf_counter()
                        for _ in range(60): run(tile)
                        torch.xpu.synchronize()
                        tm.append((perf_counter()-t)*1e6/60)
                    res[tile] = round(median(tm),2)
            print(b,match,len(set(ids.flatten().tolist())),res,flush=True)
with torch.xpu.stream(torch.xpu.Stream()): main()

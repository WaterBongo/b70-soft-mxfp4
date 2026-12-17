from pathlib import Path
from statistics import median
from time import perf_counter
import secrets,torch
from mxfp4_dynamic import _dynamic
from mxfp4_infer.speed import SpeedModel
from transformers import AutoTokenizer
from verifier.m5_speed_verifier import prefill,m3_timing,code
@torch.inference_mode()
def main():
    path=next(Path('models').glob('Qwen*'))
    model=SpeedModel(path)
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    seed=secrets.randbits(31)
    print('seed',seed,flush=True)
    torch.manual_seed(seed)
    flush=torch.empty(64<<20,device=model.device,dtype=torch.uint8)
    q=model.stream.sycl_queue
    for b in (8,16):
        x=m3_timing.prompts(tok,b,128,seed)
        z=prefill(model,x.to(model.device),flush)
        captures=[]
        for step in range(64):
            z=model.predict(z)
            if step%8==7:captures.append(model.native.last_routes.clone())
        t=torch.cat(captures).cpu().flatten(1)
        print(b,'mean routes',sum(len(row.unique()) for row in t)/len(t))
        for r in (4,8,16):
            print('r',r,'avg tiles',sum(int(((row.bincount()+r-1)//r).sum()) for row in t)/len(t))
        h,i,e,cap=2048,768,128,b*8
        a=model.embed.new_empty((cap,h))
        x=torch.randn((b,h),device='xpu',dtype=torch.bfloat16)
        coeff=torch.ones((b,8),device='xpu')/8
        z=a.new_empty((cap,i))
        y=a.new_empty((b,h),dtype=torch.float32)
        meta=a.new_empty((1+4*cap,),dtype=torch.int32)
        d=a.new_empty((cap,h),dtype=torch.float32)
        args=[]
        for j,l in enumerate(model.layers):
            args.append([t.data_ptr() for t in (x,captures[j%8][j],coeff,*l.bank.gate_up,*l.bank.down,meta,a,z,d,y)])
        def run(tile, match):
            for params in args:
                _dynamic.run(q,*params,b,e,h,i,cap,tile,True,match)
        for match in (True,False):
            for r in (4,8,16):
                ts=[]
                for rep in range(8):
                    torch.xpu.synchronize()
                    t=perf_counter()
                    run(r,match)
                    torch.xpu.synchronize()
                    ts.append((perf_counter()-t)*1000)
                print(b,r,match,round(median(ts),3),flush=True)
with torch.xpu.stream(torch.xpu.Stream()): main()

import json
import numpy as np
from statistics import median
import torch
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
from vllm.model_executor.layers.quantization.utils.fp8_utils import silu_mul_quant_fp8_packed_triton as stock
from live import live

def main():
    routes=np.load('/work/decode-routes.npz')['experts']
    torch.manual_seed(37)
    for c in (1,4,8):
        for position in (0,7,15):
            ids=torch.tensor(routes[:c,position,17,:].copy(),device='cuda',dtype=torch.int32)
            x=torch.randn(c,2048,device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            sf=torch.ones((c,16),device='cuda')
            _,_,layout,idx,align=deepgemm_moe_permute(x,sf,ids,256,None,None)
            m=layout.numel()
            h=torch.randn(m,1024,dtype=torch.bfloat16,device='cuda')
            out1=torch.empty((m,512),device='cuda',dtype=x.dtype)
            out2=torch.empty_like(out1)
            _,s1=stock(h,output_q=out1)
            s2=torch.empty_strided(s1.shape,s1.stride(),device='cuda',dtype=s1.dtype)
            def variant():
                s=torch.empty_strided(s1.shape,s1.stride(),device='cuda',dtype=s1.dtype)
                live(h,out2,s,idx)
                return out2,s
            graphs=[]; outputs=[]
            for fn in (lambda:stock(h,output_q=out1),variant):
                fn()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    output=fn()
                g.replay()
                graphs.append(g);outputs.append(output)
            rows=idx.flatten().long()
            assert rows.unique().numel()==rows.numel()
            for field in (0,1):
                a,b=[o[field] for o in outputs]
                if field==0:a,b=a.view(torch.uint8),b.view(torch.uint8)
                assert torch.equal(a[rows],b[rows])
            samples=[[],[]]
            for arm in [0,1,1,0]*4:
                g=graphs[arm];g.replay()
                t,u=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                t.record()
                for _ in range(100):g.replay()
                u.record();u.synchronize()
                samples[arm].append(t.elapsed_time(u)*10)
            print(json.dumps(dict(c=c,position=position,workspace_rows=m,live_rows=rows.numel(),align=align,
                                  experts=ids.unique().numel(),us=list(map(median,samples)),exact=True)),flush=True)
            if c==8 and position==7:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
                    for label,g in zip(('stock','live_rows'),graphs):
                        with torch.profiler.record_function(label):
                            g.replay();torch.cuda.synchronize()
                p.export_chrome_trace('/work/live.pt.trace.json.gz')
if __name__=='__main__':main()

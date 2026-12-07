import json
from statistics import median
from unittest.mock import patch
import numpy as np
import torch
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
from vllm.utils.deep_gemm import m_grouped_fp8_gemm_nt_contiguous as gemm, mk_alignment_scope

def main():
    torch.manual_seed(93)
    routes=np.load('/work/decode-routes.npz')['experts']
    layers=(0,7,27,39)
    for n,k in [(1024,2048),(2048,512)]:
        banks=[]
        for layer in layers:
            w=torch.randn(256,n,k,device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            sw=2.**torch.randint(-4,2,(256,n//128,k//128),device='cuda').float()
            x=torch.randn(16,k,device='cuda',dtype=torch.bfloat16).to(w.dtype)
            sx=2.**torch.randint(-3,2,(16,k//128),device='cuda').float()
            banks.append((w,sw,x,sx))
        for step in (0,7,15,23):
            graphs=[]; held=[]; extracted=[]
            for align in (128,64):
                args=[];indices=[]
                for layer,(w,sw,x,sx) in zip(layers,banks):
                    ids=torch.tensor(routes[:,step,layer,:].copy(),device='cuda',dtype=torch.int32)
                    with patch('vllm.utils.deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout',return_value=align):
                        a,s,layout,ix,actual=deepgemm_moe_permute(x,sx,ids,256,None,None)
                    assert actual==align, (actual,align)
                    out=torch.empty((a.shape[0],n),device='cuda',dtype=torch.bfloat16)
                    args.append(((a,s),(w,sw),out,layout));indices.append(ix.long())
                with mk_alignment_scope(align):
                    for tpl in args:gemm(*tpl)
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for tpl in args:gemm(*tpl)
                g.replay()
                extracted.append([tpl[2][ix].clone() for tpl,ix in zip(args,indices)])
                graphs.append(g);held.append(args)
            assert all(torch.equal(a,b) for a,b in zip(*extracted))
            times=[[],[]]
            for arm in [0,1,1,0]*4:
                g=graphs[arm];g.replay()
                a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                for _ in range(24):g.replay()
                b.record();b.synchronize()
                times[arm].append(a.elapsed_time(b)*1000/96)
            print(json.dumps(dict(n=n,k=k,step=step,us=list(map(median,times)),live_bit_equal=True)),flush=True)
            if step==7:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as p:
                    for label,g in zip(('align128','align64'),graphs):
                        with torch.profiler.record_function(label):
                            g.replay();torch.cuda.synchronize()
                p.export_chrome_trace(f'/work/fc-{n}.pt.trace.json.gz')
if __name__=='__main__':main()

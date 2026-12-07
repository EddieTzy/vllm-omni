import json,sys
import numpy as np
import torch
from statistics import median
from unittest.mock import patch
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
from vllm.utils.deep_gemm import m_grouped_fp8_gemm_nt_contiguous as gemm, mk_alignment_scope

def main():
    torch.manual_seed(977)
    ids=torch.tensor(np.load('/work/decode-routes.npz')['experts'][:,7,17,:].copy(),device='cuda',dtype=torch.int32)
    align=int(sys.argv[1])
    for n,k in [(1024,2048),(2048,512)]:
        x=torch.randn(8,k,device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        w=torch.randn(256,n,k,device='cuda',dtype=torch.bfloat16).to(x.dtype)
        sf=torch.ones((8,k//128),device='cuda')
        sw=torch.ones((256,n//128,k//128),device='cuda')
        graphs=[];outputs=[];keep=[]
        for block in [128,align]:
            with patch('vllm.utils.deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout',return_value=block):
                a,s,layout,idx,actual=deepgemm_moe_permute(x,sf,ids,256,None,None)
            assert actual==block
            out=torch.full((a.shape[0],n),float('nan'),device='cuda',dtype=torch.bfloat16)
            with mk_alignment_scope(block):
                def run():gemm((a,s),(w,sw),out,layout)
                run()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):run()
                g.replay()
            outputs.append(out[idx.long()].clone())
            keep.append((a,s,layout,idx,out))
            graphs.append(g)
        ref=torch.stack([torch.stack([x[i].float()@w[int(e)].float().T for e in ids[i]]) for i in range(8)])
        errors=[float((o.float()-ref).norm()/ref.norm()) for o in outputs]
        assert max(errors)<.01,errors
        times=[[],[]]
        for arm in [0,1,1,0]*3:
            g=graphs[arm];g.replay()
            t,u=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            t.record()
            for _ in range(50):g.replay()
            u.record();u.synchronize()
            times[arm].append(t.elapsed_time(u)*20)
        print(json.dumps(dict(n=n,k=k,align=align,experts=int(ids.unique().numel()),
                 equal=torch.equal(*outputs),relative_rms=errors,us=list(map(median,times)))),flush=True)
if __name__=='__main__':main()

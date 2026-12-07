"""One partially dense prefill sharing a batch with independent decodes."""
import json
from statistics import median

import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.vllm_flash_attn import flash_attn_varlen_func

def main():
    torch.manual_seed(6082)
    for start,length in [(0,2121),(0,3014),(0,3900),(500,2500),(1900,1300)]:
        end=start+length
        eligible=min(2048,end)-start
        dev='cuda'
        q=torch.randn(length,16,256,device=dev,dtype=torch.bfloat16)
        gate=torch.randn_like(q)
        page=1088
        pages=(end+page-1)//page
        kv=torch.randn(pages,page,2,512,device=dev,dtype=q.dtype)
        k,v=kv.split(256,dim=-1)
        table=torch.randperm(pages,device=dev,dtype=torch.int32)[None,:]
        req=torch.zeros(length,device=dev,dtype=torch.int32)
        pos=torch.arange(start,end,device=dev)
        count=(pos+1)//4
        # Unique blocks, including nonconsecutive subsets beyond the budget.
        priorities=torch.rand(length,(end+3)//4,device=dev)
        priorities.masked_fill_(torch.arange(priorities.shape[1],device=dev)[None,:]>=count[:,None],-1)
        scores, idx=priorities.topk(512,dim=1)
        idx=torch.where(scores<0,-1,idx).int()
        cu=torch.tensor([0,eligible],device=dev,dtype=torch.int32)
        lens=torch.tensor([start+eligible],device=dev,dtype=torch.int32)
        def sparse(sl,out):
            qsa_sparse_paged_attention(q[sl],k,v,idx[sl],table,req[sl],True,
                                       output_gate=gate[sl],out=out[sl],positions=pos[sl],compress_ratio=4)
        def call(arm,out):
            if not arm:
                sparse(slice(None),out)
                return
            y=flash_attn_varlen_func(q[:eligible],k,v,eligible,cu,start+eligible,
                                     seqused_k=lens,block_table=table,causal=True,fa_version=2)
            out[:eligible].copy_((y.float()*gate[:eligible].float().sigmoid()).to(q.dtype))
            sparse(slice(eligible,None),out)
        outs=[torch.empty_like(q) for _ in range(2)]
        graphs=[]
        for arm in [0,1]:
            call(arm,outs[arm])
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):call(arm,outs[arm])
            graphs.append(graph)
        timings=[[],[]]
        for arm in [0,1,1,0]*3:
            g=graphs[arm]
            g.replay()
            t,u=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            t.record()
            for _ in range(10):g.replay()
            u.record();u.synchronize()
            timings[arm].append(t.elapsed_time(u)/10)
        e=outs[0].float()-outs[1].float()
        print(json.dumps(dict(start=start,length=length,prefix=eligible,ms=[median(t) for t in timings],
                              relative_rms=float(e.norm()/outs[0].float().norm()),
                              tail_max_abs=float(e[eligible:].abs().max()),max_abs=float(e.abs().max()))),flush=True)

if __name__=='__main__':main()

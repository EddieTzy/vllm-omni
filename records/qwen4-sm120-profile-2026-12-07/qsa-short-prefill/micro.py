import json
from statistics import median
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

def main():
    torch.manual_seed(77)
    dev='cuda'
    for b,l in [(1,128),(1,512),(1,1024),(1,2048),(8,128),(8,512),(8,2048)]:
        n=b*l
        q=torch.randn(n,16,256,device=dev,dtype=torch.bfloat16)
        gate=torch.randn_like(q)
        page=1088
        pages=(l+page-1)//page
        kv=torch.randn(b*pages,page,2,512,device=dev,dtype=q.dtype)
        k,v=kv.split(256,dim=-1)
        table=torch.randperm(b*pages,device=dev,dtype=torch.int32).view(b,pages)
        req=torch.arange(b,device=dev,dtype=torch.int32).repeat_interleave(l)
        pos=torch.arange(l,device=dev).repeat(b)
        idx=torch.arange(512,device=dev,dtype=torch.int32)[None,:].expand(n,-1).contiguous()
        idx.masked_fill_(idx>=(pos[:,None]+1)//4,-1)
        def sparse():
            return qsa_sparse_paged_attention(q,k,v,idx,table,req,True,output_gate=gate,positions=pos,compress_ratio=4)
        def dense():
            gathered=kv[table[req.long(),pos//page].long(),pos%page]
            keys,vals=gathered.view(b,l,2,512).transpose(1,2).split(256,dim=-1)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y=F.scaled_dot_product_attention(q.view(b,l,16,256).transpose(1,2),keys,vals,is_causal=True,enable_gqa=True)
            y=y.transpose(1,2).reshape_as(q)
            return (y.float()*torch.sigmoid(gate.float())).to(q.dtype)
        a,z=sparse(),dense()
        err=(a.float()-z.float())
        def bench(fn):
            x=torch.cuda.Event(enable_timing=True); y=torch.cuda.Event(enable_timing=True)
            x.record()
            for _ in range(10): fn()
            y.record(); y.synchronize()
            return x.elapsed_time(y)/10
        times=[[],[]]
        for arm in [0,1,1,0]*2: times[arm].append(bench([sparse,dense][arm]))
        print(json.dumps(dict(batch=b,length=l,sparse_ms=median(times[0]),dense_ms=median(times[1]),max_abs=err.abs().max().item(),relative_rms=(err.norm()/a.float().norm()).item())),flush=True)
if __name__=='__main__': main()

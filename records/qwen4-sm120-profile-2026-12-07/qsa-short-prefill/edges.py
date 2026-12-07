import json
import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.vllm_flash_attn import flash_attn_varlen_func

def main():
    torch.manual_seed(818)
    for lengths,qlens in [([127,512,2047,2048],[127,512,2047,2048]),([511,1089,2048],[11,101,65])]:
        dev='cuda'
        page=1088
        n=sum(qlens)
        b=len(lengths)
        table=torch.randperm(b*2,device=dev,dtype=torch.int32).reshape(b,2)
        kv=torch.randn((2*b,page,2,512),device=dev,dtype=torch.bfloat16)
        k,v=kv.split(256,dim=-1)
        pos=torch.cat([torch.arange(l-z,l,device=dev) for l,z in zip(lengths,qlens)])
        req=torch.repeat_interleave(torch.arange(b,device=dev,dtype=torch.int32),torch.tensor(qlens,device=dev))
        q=torch.randn(n,16,256,device=dev,dtype=torch.bfloat16)
        gate=torch.randn_like(q)
        idx=torch.arange(512,device=dev,dtype=torch.int32)[None,:].expand(n,-1).contiguous()
        # Reverse each row's complete block order to avoid relying on sorted top-k.
        num=(pos[:,None]+1)//4
        idx=torch.where(idx<num,num-1-idx,-1).int()
        a=qsa_sparse_paged_attention(q,k,v,idx,table,req,True,output_gate=gate,positions=pos,compress_ratio=4)
        cu=torch.tensor([0]+qlens,device=dev,dtype=torch.int32).cumsum(0,dtype=torch.int32)
        y=flash_attn_varlen_func(q,k,v,max(qlens),cu,max(lengths),seqused_k=torch.tensor(lengths,device=dev,dtype=torch.int32),block_table=table,causal=True,fa_version=2)
        z=(y.float()*gate.float().sigmoid()).to(q.dtype)
        err=a.float()-z.float()
        maxerr=float(err.abs().max())
        rrms=float(err.norm()/a.float().norm())
        assert maxerr<.03 and rrms<.01
        print(json.dumps(dict(lengths=lengths,qlens=qlens,max_abs=maxerr,relative_rms=rrms)),flush=True)
if __name__=='__main__': main()

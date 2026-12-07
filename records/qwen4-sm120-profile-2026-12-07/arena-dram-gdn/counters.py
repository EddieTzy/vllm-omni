import numpy as np
import torch
from unittest.mock import patch
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
from vllm.utils.deep_gemm import m_grouped_fp8_gemm_nt_contiguous as gemm, mk_alignment_scope

torch.manual_seed(35)
data=np.load('/work/decode-routes.npz')['experts']
active=np.array([[len(np.unique(data[:,t,l,:])) for l in range(40)] for t in range(24)])
order=np.argsort(active,axis=None,kind="stable")
samples=[np.unravel_index(order[i],active.shape) for i in np.linspace(0,959,9,dtype=int)]
for n,k in ((1024,2048),(2048,512)):
    w=torch.randn(256,n,k,device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    sw=torch.full((256,n//128,k//128),0.0625,device='cuda')
    x=torch.randn(16,k,device='cuda',dtype=torch.bfloat16).to(w.dtype)
    sx=torch.ones(16,k//128,device='cuda')
    for t,l in samples:
        ids=torch.tensor(data[:,t,l,:].copy(),device="cuda",dtype=torch.int32)
        print(n,k,int(t),int(l),int(active[t,l]),flush=True)
        align=128
        with patch('vllm.utils.deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout',return_value=align):
            a,s,layout,ix,actual=deepgemm_moe_permute(x,sx,ids,256,None,None)
        assert align==actual
        out=torch.empty(a.shape[0],n,dtype=torch.bfloat16,device='cuda')
        with mk_alignment_scope(align):
            gemm((a,s),(w,sw),out,layout)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f'fc{n}_align{align}')
            torch.cuda.cudart().cudaProfilerStart()
            gemm((a,s),(w,sw),out,layout)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            torch.cuda.nvtx.range_pop()

import numpy as np
import torch
from unittest.mock import patch
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import deepgemm_moe_permute
from vllm.utils.deep_gemm import m_grouped_fp8_gemm_nt_contiguous as gemm, mk_alignment_scope

torch.manual_seed(35)
data=np.load('/work/decode-routes.npz')['experts']
ids=torch.tensor(data[:,7,7,:].copy(),device='cuda',dtype=torch.int32)
print('selected active experts',ids.unique().numel(),flush=True)
for n,k in ((1024,2048),(2048,512)):
    w=torch.randn(256,n,k,device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    sw=torch.full((256,n//128,k//128),0.0625,device='cuda')
    x=torch.randn(16,k,device='cuda',dtype=torch.bfloat16).to(w.dtype)
    sx=torch.ones(16,k//128,device='cuda')
    for align in (128,64):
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

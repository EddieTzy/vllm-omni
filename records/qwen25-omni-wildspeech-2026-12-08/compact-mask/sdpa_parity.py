"""Check exact attention results and finite gradients under SDPA, on CUDA."""
import json
import torch
import torch.nn.functional as F

torch.manual_seed(84)
for batch, heads, length in [(1, 4, 64), (2, 16, 69), (4, 8, 257)]:
    qkv = [torch.randn(batch, heads, length, 64, device='cuda', requires_grad=True) for _ in range(3)]
    probe = torch.randn_like(qkv[0])
    indices = torch.arange(length, device='cuda') // 8
    difference = indices[None,:]-indices[:,None]
    for left,right in [(0,0),(1,0),(0,1),(1,1)]:
        outputs=[]
        gradients=[]
        for dim in [(batch, heads), (1, 1)]:
            diff = difference.expand(*dim, length, length)
            mask=(diff >= -left) & (diff <= right)
            out=F.scaled_dot_product_attention(*qkv,attn_mask=mask,is_causal=False)
            outputs.append(out.detach())
            gradients.append(torch.autograd.grad(out,qkv,probe))
        deltas=[(a-b).abs().max().item() for a,b in zip(gradients[0],gradients[1])]
        for a,b in zip(gradients[0],gradients[1]):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(*outputs,rtol=1e-5,atol=1e-6)
        print(json.dumps(dict(batch=batch,heads=heads,length=length,left=left,right=right,
            output_max_abs=(outputs[0]-outputs[1]).abs().max().item(),grad_max_abs=deltas)),flush=True)

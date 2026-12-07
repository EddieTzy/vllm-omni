"""Cold expert weights across layers, with the same top-k routes in both arms."""
import json
from statistics import median
from unittest.mock import patch
import torch
from replay import grouped, ops, routes, weights
from vllm.config import VllmConfig, set_current_vllm_config

def main():
    torch.manual_seed(3208)
    layers=(0,7,27,39)
    banks=[(weights((256,1024,2048)),weights((256,2048,512))) for _ in layers]
    ws=[torch.full((256,h//128,w//128),.03125,device="cuda") for h,w in [(1024,2048),(2048,512)]]
    stock=ops._prepare_expert_assignment
    for c in [1,4,8]:
        x=torch.randn(c,2048,device="cuda",dtype=torch.bfloat16)
        gates=torch.full((c,8),.125,device="cuda")
        for step in [0,7,15]:
            ids=[torch.tensor(routes[:c,step,l,:].copy(),device="cuda",dtype=torch.int32) for l in layers]
            def forward():
                return [ops.fused_experts_impl(x,w1,w2,gates,idx,use_fp8_w8a8=True,
                    global_num_experts=256,w1_scale=ws[0],w2_scale=ws[1],block_shape=[128,128])
                    for (w1,w2),idx in zip(banks,ids)]
            graphs=[]; outputs=[]
            for fn in [stock,grouped]:
                with patch.object(ops,"_prepare_expert_assignment",fn):
                    tmp=forward()
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g): out=forward()
                    graphs.append(g); outputs.append(out)
            times=[[],[]]
            for arm in [0,1,1,0]*4:
                g=graphs[arm]; g.replay()
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                for _ in range(40):g.replay()
                end.record();end.synchronize()
                times[arm].append(begin.elapsed_time(end)/160)
            print(json.dumps(dict(c=c,step=step,stock=times[0],grouped=times[1],
                   bit_equal=all(torch.equal(a,b) for a,b in zip(*outputs)),
                   max_abs=max(float((a.float()-b.float()).abs().max()) for a,b in zip(*outputs)))),flush=True)
if __name__=="__main__":
    with set_current_vllm_config(VllmConfig()):
        main()

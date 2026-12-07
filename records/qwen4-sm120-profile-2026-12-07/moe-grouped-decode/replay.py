"""Isolate expert route grouping on fixed, captured top-k IDs (SM120, TP1)."""
import importlib
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
from vllm.config import VllmConfig, set_current_vllm_config

ops = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
routes = np.load(Path(__file__).with_name("decode-routes.npz"))["experts"]

def grouped(topk_ids, config, num_tokens, top_k_num, global_num_experts, expert_map, **kwargs):
    assert expert_map is None and num_tokens == topk_ids.shape[0]
    return ops.moe_align_block_size(topk_ids,config["BLOCK_SIZE_M"],global_num_experts,expert_map)

def weights(shape):
    return torch.randn(shape,device="cuda",dtype=torch.bfloat16).to(torch.float8_e4m3fn)

def run():
    torch.manual_seed(3208)
    k,n,e=2048,512,256
    w1,w2=weights((e,2*n,k)),weights((e,k,n))
    scales=[torch.full((e,h//128,w//128),.03125,device="cuda") for h,w in [(2*n,k),(k,n)]]
    stock=ops._prepare_expert_assignment
    for c in [1,2,4,8]:
        x=torch.randn(c,k,device="cuda",dtype=torch.bfloat16)
        gates=torch.full((c,8),.125,device="cuda")
        for step in (0,7,15):
            for layer in (0,7,27,39):
                ids=torch.tensor(routes[:c,step,layer,:].copy(),device="cuda",dtype=torch.int32)
                def call():
                    return ops.fused_experts_impl(x,w1,w2,gates,ids,use_fp8_w8a8=True,
                        global_num_experts=e,w1_scale=scales[0],w2_scale=scales[1],block_shape=[128,128])
                times=[[],[]]; outs=[]
                for arm in [0,1,1,0]:
                    with patch.object(ops,"_prepare_expert_assignment",[stock,grouped][arm]):
                        out=call()
                        if len(outs)<2: outs.append(out.clone())
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g): out=call()
                        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        g.replay();start.record()
                        for _ in range(25):g.replay()
                        end.record();end.synchronize()
                        times[arm].append(start.elapsed_time(end)/25)
                err=(outs[0].float()-outs[1].float()).abs()
                print(json.dumps(dict(c=c,step=step,layer=layer,experts=int(ids.unique().numel()),
                      stock_ms=median(times[0]),grouped_ms=median(times[1]),
                      max_abs=float(err.max()),bit_equal=torch.equal(*outs))),flush=True)
if __name__=="__main__":
    with set_current_vllm_config(VllmConfig()):
        run()

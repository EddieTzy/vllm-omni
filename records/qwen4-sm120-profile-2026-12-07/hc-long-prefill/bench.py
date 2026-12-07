import json
import statistics

import torch
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_triton

torch.manual_seed(20261207)
def baseline(low, xn, weight):
    return hc_gate_mix(xn, torch.nn.functional.linear(low,weight), 4)

def graph(fn,banks):
    for args in banks:
        fn(*args)
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for args in banks:
            fn(*args)
    return g

def measure(g):
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(10): g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/40

def rand(m,n):
    return torch.randn(m,n,device='cuda',dtype=torch.bfloat16)
for m in (33,64,128,256,512,1024,2048,3072,4096):
    banks=[(rand(m,256),rand(m,8192),rand(8192,256)*0.0625) for _ in range(4)]
    x,y=baseline(*banks[0]),hc_up_gate_mix_triton(*banks[0])
    err=(x.float()-y.float()).abs()
    graphs=[graph(fn,banks) for fn in (baseline,hc_up_gate_mix_triton)]
    times=[[],[]]
    for idx in (0,1,1,0)*3: times[idx].append(measure(graphs[idx]))
    med=[statistics.median(t) for t in times]
    print(json.dumps(dict(m=m,us=med,speedup=med[0]/med[1],max_abs=err.max().item(),rms=err.square().mean().sqrt().item(),samples=times)),flush=True)

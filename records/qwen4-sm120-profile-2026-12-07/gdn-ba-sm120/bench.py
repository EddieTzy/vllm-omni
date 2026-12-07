import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig, shape_dynamic_skinny_gemm

torch.manual_seed(71)
root = Path('/weights')
index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
weights = []
for layer in (0, 1, 2):
    pair = []
    for component in ('b', 'a'):
        key = f'model.language_model.layers.{layer}.linear_attn.in_proj_{component}.weight'
        with safe_open(root/index[key], framework='pt') as f:
            pair.append(f.get_tensor(key))
    weights.append(torch.cat(pair).cuda().contiguous())
print('weight', weights[0].shape, weights[0].dtype, flush=True)

def capture(fn, x):
    for w in weights:
        fn(x, w)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            for w in weights:
                fn(x, w)
    return graph

def measure(graph):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(20):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)*1000/(20*8*len(weights))

for m in (1, 4, 8, 16):
    x = torch.randn(m, 2048, dtype=torch.bfloat16, device='cuda')
    ref = torch.nn.functional.linear
    config = SkinnyGemmConfig(min(m,16), 64, 2, k_unroll=2)
    def candidate(x, w):
        return shape_dynamic_skinny_gemm(x, w, config)
    targets = [ref(x,w) for w in weights]
    outputs = [candidate(x,w) for w in weights]
    torch.cuda.synchronize()
    errors = [float((a.float()-b.float()).abs().max()) for a,b in zip(targets,outputs)]
    cosine = [float(torch.nn.functional.cosine_similarity(a.float().flatten(),b.float().flatten(),dim=0)) for a,b in zip(targets,outputs)]
    graphs = [capture(fn,x) for fn in (ref,candidate)]
    samples = [[],[]]
    for i in [0,1,1,0]*4:
        samples[i].append(measure(graphs[i]))
    print(json.dumps(dict(m=m, us=[statistics.median(s) for s in samples], maxerr=max(errors), cosine=min(cosine), samples=samples)),flush=True)

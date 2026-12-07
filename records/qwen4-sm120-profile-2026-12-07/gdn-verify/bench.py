import csv
import math
import statistics
import sys
import torch
from vllm import _custom_ops as ops
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import fused_gdn_decode_post_conv_mtp_triton

torch.manual_seed(20261208)
torch.set_default_device("cuda")
native = ops.fused_gdn_decode_post_conv_mtp
alt = fused_gdn_decode_post_conv_mtp_triton

def inputs(batch, width):
    rows = batch * width
    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16)
    ab = rand(rows, 64)
    slots = (torch.randperm(rows, dtype=torch.int32) + 1).reshape(batch, width)
    return [rand(rows, 8192), ab[:, :32], ab[:, 32:], rand(32).float(), rand(32),
            slots, torch.arange(0, rows + 1, width, dtype=torch.int32),
            torch.randint(1, width+1, (batch,), dtype=torch.int32),
            torch.randn(rows+1,32,128,128)*0.1, rand(rows,32,128), rand(128),
            rand(rows,32,128), 128**-0.5, 1e-6, "sigmoid"]

def execute(fn, p):
    if fn is native:
        fn(*p, enable_pdl=False)
    else:
        fn(*p)

if sys.argv[1] == "counters":
    for width in (1,2,3):
        p = inputs(16, width)
        execute(native,p)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        execute(native,p)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    sys.exit()

writer=csv.writer(sys.stdout)
writer.writerow(["B","banks","native_us","triton_us","out_max_abs","state_max_abs","out_rel_l2","state_rel_l2"])
for batch in (1,4,8,16,32):
    p=inputs(batch,3)
    q=p.copy()
    for i in (8,11):
        q[i]=p[i].clone()
    execute(native,p)
    execute(alt,q)
    def err(i):
        d=q[i].float()-p[i].float()
        return d.abs().max().item(),(d.norm()/p[i].float().norm()).item()
    om, ol=err(11)
    sm, sl=err(8)
    banks=max(4, math.ceil(160/(batch*6)))
    args=[inputs(batch,3) for _ in range(banks)]
    graphs=[]
    for fn in (native,alt):
        execute(fn,args[0])
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for arg in args:
                execute(fn,arg)
        graphs.append(g)
    samples=[[],[]]
    for arm in [0,1,1,0]*5:
        g=graphs[arm]
        g.replay()
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(8):
            g.replay()
        end.record()
        end.synchronize()
        samples[arm].append(start.elapsed_time(end)*1000/(8*banks))
    writer.writerow([batch,banks,*map(statistics.median,samples),om,sm,ol,sl])
    sys.stdout.flush()
    if batch==16:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for fn in (native,alt):
                for arg in args:
                    execute(fn,arg)
            torch.cuda.synchronize()
        prof.export_chrome_trace("/work/gdn-verify.pt.trace.json.gz")

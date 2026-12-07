import inspect
import statistics
import types
import torch
from pathlib import Path
exec(Path("/work/bench.py").read_text().split('if sys.argv[1]')[0])
module=inspect.getmodule(alt)
body=inspect.getsource(alt)
for batch in (4,16,32):
    args=[inputs(batch,3) for _ in range(8)]
    graphs=[]
    labels=["native","16x2","32x2","64x4","128x4"]
    for label in labels:
        fn=native
        if label!="native":
            tile,warps=label.split("x")
            patched=body.replace("32 if heads < num_cus else 64",tile).replace("2 if heads > 4 * num_cus else 4",warps)
            scope=vars(module).copy()
            exec(patched,scope)
            fn=scope[alt.__name__]
        p=inputs(batch,3)
        q=p.copy()
        for i in (8,11):
            q[i]=p[i].clone()
        execute(native,p)
        execute(fn,q)
        for i in (8,11):
            torch.testing.assert_close(p[i],q[i],rtol=0.02,atol=0.002)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for arg in args:
                execute(fn,arg)
        graphs.append(g)
    samples={label:[] for label in labels}
    for i in range(6):
        order=list(zip(labels,graphs))
        for label,g in (order if i%2==0 else reversed(order)):
            g.replay()
            s,e=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            s.record()
            for j in range(8):
                g.replay()
            e.record()
            e.synchronize()
            samples[label].append(s.elapsed_time(e)*1000/64)
    print(batch,{k:round(statistics.median(v),2) for k,v in samples.items()},flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        for g in graphs:
            g.replay()
        torch.cuda.synchronize()
    prof.export_chrome_trace(f"/work/tiles-b{batch}.json.gz")

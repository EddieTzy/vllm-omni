import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill

torch.manual_seed(2237)
for length, dtype in ((257, torch.bfloat16), (2048, torch.bfloat16), (2305, torch.bfloat16), (2305, torch.float8_e4m3fn)):
    n = length
    pages=(length+255)//256
    q=torch.randn(n,16,128,device='cuda',dtype=torch.bfloat16).to(dtype)
    cache=torch.randn(pages,64,1,128,device='cuda',dtype=torch.bfloat16).to(dtype)
    table=torch.randperm(pages,device='cuda',dtype=torch.int32)[None,:]
    offsets=torch.tensor([0,n],device='cuda',dtype=torch.int32)
    visible=torch.arange(1,n+1,device='cuda',dtype=torch.int32)//4
    def get(budget):
        out=torch.empty(n,512,device='cuda',dtype=torch.int32)
        torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        extra={} if budget is None else {'max_logits_bytes':budget}
        qsa_select_paged_prefill(q,cache,table,offsets,visible,2048,4,length,out,length,'persistent',**extra)
        torch.cuda.synchronize()
        return out,torch.cuda.max_memory_allocated()-base
    get(None)
    a,old=get(None)
    for budget in ([64<<20, 1<<20, 4] if length == 257 else [64<<20, 1<<20]):
        b,new=get(budget)
        same_order=torch.equal(a,b)
        same_set=torch.equal(a.sort(dim=-1).values,b.sort(dim=-1).values)
        assert same_set
        print(dtype,length,budget,old,new,same_order,same_set,flush=True)
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    profile_memory=True,
) as prof:
    with torch.profiler.record_function("stock_workspace"):
        get(None)
    with torch.profiler.record_function("bounded_workspace"):
        get(64<<20)
prof.export_chrome_trace('/work/allocator.pt.trace.json.gz')

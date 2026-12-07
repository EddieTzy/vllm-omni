import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill, _prefill_logits, qsa_prefill_logits_width

torch.manual_seed(2237)
for length, dtype in ((257, torch.bfloat16), (2048, torch.bfloat16), (2305, torch.bfloat16), (2305, torch.float8_e4m3fn)):
    n = length
    pages=(length+255)//256
    q=torch.randn(n,4,128,device='cuda',dtype=torch.bfloat16).to(dtype)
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
    repeat,_=get(None)
    width=qsa_prefill_logits_width(length,4,pages*64)
    buf=torch.full((n*width,),-torch.inf,device='cuda',dtype=torch.float32)
    logits=_prefill_logits(q,cache,table,offsets,visible,buf,length,width,0,n)
    def selected_scores(idx):
        valid=idx>=0
        assert ((idx<visible[:,None]) | ~valid).all()
        values=logits.gather(1,idx.clamp_min(0).long()).masked_fill(~valid,-torch.inf)
        return values.sort(dim=1,descending=True).values
    optimal=logits.topk(min(512,width),dim=1).values
    def is_optimal(idx):
        vals=selected_scores(idx)
        return torch.equal(vals[:,:optimal.shape[1]],optimal) and bool(torch.isneginf(vals[:,optimal.shape[1]:]).all())
    for budget in ([64<<20, 1<<20, 4] if length == 257 else [64<<20, 1<<20]):
        b,new=get(budget)
        same_order=torch.equal(a,b)
        same_set=torch.equal(a.sort(dim=-1).values,b.sort(dim=-1).values)
        changed=int((a.sort(dim=1).values!=b.sort(dim=1).values).any(1).sum())
        self_diff=int((a.sort(dim=1).values!=repeat.sort(dim=1).values).any(1).sum())
        print("row_set_diff",changed,"stock_repeat_diff",self_diff,"both_optimal",is_optimal(a),is_optimal(b),flush=True)
        assert is_optimal(a) and is_optimal(b)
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

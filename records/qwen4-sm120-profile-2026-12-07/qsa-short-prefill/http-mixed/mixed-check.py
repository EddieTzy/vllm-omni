import json
from dataclasses import replace
from types import SimpleNamespace

import torch
from vllm.models.qwen4_exp.nvidia import model  # Initialize the model owner before the attention module.
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl, Qwen4ExpQSANvidiaMetadata


def check():
    torch.manual_seed(8183)
    device = "cuda"
    lengths = [2400, 2053, 2048, 1421, 763]
    queries = [1, 1, 520, 700, 763]
    seq_lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    table = torch.randperm(15, device=device, dtype=torch.int32).reshape(5, 3)
    positions = torch.cat([torch.arange(n-q, n, device=device) for n,q in zip(lengths, queries)])
    indices = torch.arange(512, device=device, dtype=torch.int32).expand(sum(queries), -1)
    blocks = ((positions[:, None]+1)//4).clamp_max(512)
    indices = torch.where(indices < blocks, blocks-1-indices, -1).int()
    req = torch.repeat_interleave(torch.arange(5, device=device, dtype=torch.int32), torch.tensor(queries, device=device))
    kv = torch.randn(15,1088,2,512,device=device,dtype=torch.bfloat16).transpose(1,2)
    q = torch.randn(sum(queries),16,256,device=device,dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    impl = object.__new__(Qwen4ExpQSAImpl)
    impl.num_heads, impl.num_kv_heads = 16, 2
    impl.kv_cache_dtype, impl.head_size, impl.cache_head_size = "bfloat16", 256, 256
    impl.scale, impl.index_group, impl.is_nvfp4 = 256**-.5, None, False
    layer = SimpleNamespace(q_dtype=torch.bfloat16, indexer=SimpleNamespace(compress_ratio=4))
    meta = Qwen4ExpQSANvidiaMetadata(
        num_actual_tokens=sum(queries), max_query_len=max(queries), block_table=table,
        slot_mapping=torch.empty(0,device=device,dtype=torch.int64),
        num_decodes=2, num_decode_tokens=2, flashinfer_prefill=None, seq_lens=seq_lens)
    offsets = torch.tensor([0, *queries[2:]],device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
    def forward(metadata):
        out = torch.full_like(q, float("nan"))
        return impl.forward(layer,q,kv,metadata,out,token_to_req=req,use_prefill_config=True,
                            output_gate=gate,block_indices=indices,positions=positions)
    stock = forward(meta)
    new_meta = replace(meta, dense_q_offsets=offsets, dense_max_k=max(lengths[2:]))
    candidate = forward(new_meta)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function("stock_mixed_qsa"):
            forward(meta)
        with torch.profiler.record_function("candidate_mixed_qsa"):
            forward(new_meta)
        torch.cuda.synchronize()
    prof.export_chrome_trace("/work/mixed-operator.pt.trace.json.gz")
    assert torch.equal(stock[:2],candidate[:2])
    err = stock[2:].float()-candidate[2:].float()
    rel = (err.norm()/stock[2:].float().norm()).item()
    assert rel < .01 and err.abs().max().item() < .03
    print(json.dumps(dict(decode_bit_exact=True, lengths=lengths, queries=queries, prefill_rms=rel, max_abs=err.abs().max().item())))


if __name__ == '__main__':
    check()

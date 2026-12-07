"""Exercise the real split and metadata builder with CPU-side shape fixtures."""
import torch
from types import SimpleNamespace
from vllm.models.qwen4_exp.nvidia import model  # Initialize the model owner before the attention module.
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSANvidiaMetadataBuilder


def check():
    builder = object.__new__(Qwen4ExpQSANvidiaMetadataBuilder)
    builder.reorder_batch_threshold = 1
    builder.is_nvfp4 = builder.use_flashinfer = False
    builder.dense_budget = 2048
    def run(lengths, queries, expect, *, upper=True, causal=True):
        cu = torch.tensor([0,*queries],dtype=torch.int32).cumsum(0,dtype=torch.int32)
        lens = torch.tensor(lengths,dtype=torch.int32)
        cm = SimpleNamespace(max_seq_len=max(lengths),max_query_len=max(queries),num_reqs=len(lengths),
                             num_actual_tokens=sum(queries),query_start_loc=cu,query_start_loc_cpu=cu,
                             seq_lens=lens,seq_lens_cpu_upper_bound=lens if upper else None,
                             block_table_tensor=torch.empty(len(lengths),3,dtype=torch.int32),
                             slot_mapping=torch.empty(0,dtype=torch.int64),causal=causal)
        md = builder.build(0,cm)
        assert (md.dense_q_offsets is not None) == (expect is not None)
        if expect is not None:
            assert md.dense_q_offsets.tolist() == expect
            assert md.dense_max_k == max(lengths[md.num_decodes:])
    run([2400,2053,2048,1421,763],[1,1,520,700,763],[0,520,1220,1983])
    run([2400,2049],[1,513],None)
    run([2400,2048],[1,513],None,upper=False)
    run([2048,1024],[510,2],[0,510,512])
    run([2048,1024],[509,2],None)
    run([2048,1024],[510,2],None,causal=False)
    run([2010,2020],[1,1],None)
    run([2048],[2048],None)
    run([2049],[2049],None)
    print("9 metadata cases passed")


if __name__=="__main__":
    check()

from unittest.mock import patch
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

cases=[
        (16384, 4096, 4, 512, 64 * 1024**2),
        (512, 257, 4, 512, 512 * 128 * 4),
        (8192, 262144, 4, 512, 512 * 1024**2),
        (16384, 4096, 4, 2, 2 * 1024**2),
        (16384, -1, 4, 512, 512 * 1024**2),
    ]
for tokens,length,ratio,mb,expected in cases:
    with patch.object(qsa_indexer.envs,'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB',mb):
        assert qsa_indexer.qsa_prefill_workspace_bytes(tokens,length,ratio)==expected
print(f'{len(cases)} workspace-bound cases passed')

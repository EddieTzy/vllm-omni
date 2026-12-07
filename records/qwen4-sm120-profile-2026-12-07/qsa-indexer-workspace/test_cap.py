import pytest

from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops


@pytest.mark.parametrize(
    ("tokens", "length", "ratio", "limit_mb", "expected_bytes"),
    [
        (16384, 4096, 4, 512, 64 * 1024**2),
        (512, 257, 4, 512, 512 * 128 * 4),
        (8192, 262144, 4, 512, 512 * 1024**2),
        (16384, 4096, 4, 2, 2 * 1024**2),
        (16384, -1, 4, 512, 512 * 1024**2),
    ],
)
def test_qsa_prefill_workspace_cap(
    monkeypatch, tokens, length, ratio, limit_mb, expected_bytes
):
    monkeypatch.setattr(qsa_indexer_ops.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", limit_mb)
    assert qsa_indexer_ops.qsa_prefill_workspace_bytes(tokens, length, ratio) == expected_bytes

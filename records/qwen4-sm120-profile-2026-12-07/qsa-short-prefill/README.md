# Qwen4 on SM120: paged dense attention for short, all-prefill batches

For Qwen4-35B-A3B-FP8, QSA selects up to 512 complete groups of four plus the current partial group. With full context length at most 2048, every causally visible token is retained. This prototype preserves the indexer, KV update and decoder, replacing only the attention calculation with paged FlashAttention v2 and applying the original sigmoid output gate. HF weight precision is FP8; the tested main KV cache is BF16. Runtime and GPU match the parent baseline.

The prototype is an experimental overlay for this pinned image. It uses host-side maximum context length, not just query length, to guard mixed-length batches and cached prefixes. Batches containing decode rows, contexts above the budget, HiSparse and non-BF16 main KV take the stock path. The patch was tested only on TP1 / SM120. Test and feature guards would need review before wider use. Related upstream ROCm implementation: https://github.com/vllm-project/vllm/pull/68250

## Measurements

In b1, a1, a2, b2 order, stock and candidate each booted twice. Each workload warmed once, followed by six unprofiled timings of a single offline generate call, greedy, one output token, same synthetic prompt token IDs. max_num_seqs=8, max_num_batched_tokens=16384, no MTP, no prefix reuse, same auto expert backend. Latency is entire batch time to complete the first generated token, including Python frontend overhead. It is not HTTP streaming TTFT. Mixed lengths are 128, 256, 383, 512, 769, 1024, 1536, 2048. Edge batches pair 2047 and 2048. The 2049 control falls back. Per-boot medians and between-boot/output comparisons are in summary.json.

micro.py includes the cost of gathering KV from pages for an SDPA baseline. paged.py reads the KV in place. Operator tests use synthetic BF16 Q/K/V, 16 query heads, 2 KV heads, head dim 256, page size 1088, gate and a randomly permuted physical block table. edges.py additionally reverses the order of complete blocks and covers unequal lengths with and without a cached prefix. Timings are CUDA event times, with interleaved arms. Raw logs and source are included.

The recorded traces are separate C8×2048 calls after timings. They can be opened in Perfetto. Run analyze.py to reproduce per-boot medians and matched full-model top-1/logprob checks. Real text samples in *-text.json are short smoke tests and not a task-quality benchmark.

| Workload | Pair 1 stock → candidate (ms) | Pair 2 stock → candidate (ms) |
|---|---:|---:|
| C1 × 512 | 101.1 → 109.8 | 107.1 → 102.4 |
| C1 × 2048 | 101.1 → 106.3 | 106.4 → 105.5 |
| C8 × 2048 | 520.9 → 453.3 | 520.0 → 455.4 |
| C8 mixed | 248.7 → 219.8 | 226.3 → 209.2 |
| C2 2047 + 2048 | 143.8 → 127.0 | 143.8 → 127.0 |
| C1 × 2049 (fallback control) | 115.7 → 114.1 | 110.7 → 105.7 |

C8 × 2048 full-model traces record 20 split-K sparse QSA kernels totaling 87.62 ms plus 20 merge kernels totaling 5.79 ms in stock. The prototype records 20 FlashAttention forward kernels totaling 11.02 ms, plus gate operations and other overhead. The paired unprofiled batch wall times above are the end-to-end result.

For the eight short natural-language/code generation checks, 5/8 had identical eight-token continuations and 7/8 had the same first token. First-token changes also occurred on synthetic inputs (including both rows in the C2 boundary workload). The baseline's C8 synthetic output varied between boots as well. These observations do not establish task quality. C1 timings have no consistent improvement. The strongest case is batched first-token latency on BF16 KV.

The diagnostic overlay evaluated both attention functions on identical model activations, then returned the stock output to the next layer. In the natural-text forward with 349 real query rows, the 10 QSA layers had relative RMS differences of 0.0782–0.1173%. Other recorded row counts include engine warmup and are excluded from this range. This check covers one eligible step, not all inputs or model-level accuracy. The paged operator prefix tests gave relative RMS differences of 0.155% (unequal fresh contexts) and 0.275% (unequal cached-prefix extensions).

Subsequent experiments cover [fixed-batch quality with an independent holdout](fixed-replay/strict/README.md) and [HTTP mixed-batch routing on RTX PRO 6000](http-mixed/README.md).

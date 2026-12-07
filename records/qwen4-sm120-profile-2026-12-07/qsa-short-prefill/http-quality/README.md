# Streaming HTTP and task scoring for NVIDIA QSA prefill

Follow-up to ../qsa-short-prefill. Same real Qwen4-35B-A3B-FP8 weights, BF16 main KV, RTX PRO 6000 96 GB, vLLM Qwen4 image, default expert dispatch. Baseline uses the stock image; candidate uses exactly the earlier prototype. Independent server order is stock, candidate, candidate, stock. Streaming tests use the vLLM Python HTTP server on localhost. MTP and prefix caching are off, with max context 4096, max batched tokens 16384, max sequences 8. No profiler ran during timing. The operator traces from the preceding phase are archived in the sibling directory.

- client.py sends 2048 prompt token IDs and asks for eight output tokens via /v1/completions. TTFT measures send to first SSE containing nonempty text. Empty chunks are skipped. Output text can contain more than one token per event. Each workload runs 12 times and excludes the initial two warmup repetitions. The single workload keeps one request in flight. Burst launches eight together; staggered launches the eight 50 ms apart. The engine chooses actual batch composition. This is a synthetic local serving workload, not an Internet or sustained open-loop throughput test.
- Quality is 320 public cais/mmlu questions: the first 80 test rows of each of four subjects. The five dev demonstrations in each subject precede each question. Prompts are shuffled deterministically and sent in waves of eight, requesting one greedy completion token restricted to the four letter choices. Per-question prediction, correct letter, prompt length, and returned top logprobs are retained. The sample is a paired forced-choice sanity check rather than full MMLU, chain-of-thought evaluation, or open-ended answer quality. Prompt length within 2048 alone does not prove every scheduled step dispatched to the candidate.
- Fetch the question text with get_data.py. dataset.sha256 pins this run's prompt set. analyze.py reproduces TTFT means and percentiles by boot and paired correct/wrong transitions. HTTP JSONL records are host monotonic times on the same client instance, requiring no server/client clock alignment.

## Results

Each cell shows stock → candidate. Percentiles and underlying samples are in summary.json and the per-boot JSONL files.

| Workload | Mean TTFT, pair 1 (ms) | Mean TTFT, pair 2 (ms) | P95 TTFT, pair 1 (ms) | P95 TTFT, pair 2 (ms) |
|---|---:|---:|---:|---:|
| C1 | 114 → 111 | 141 → 121 | 125 → 115 | 156 → 136 |
| Eight submitted together | 504 → 526 | 562 → 527 | 575 → 595 | 618 → 600 |
| Eight, 50 ms apart | 293 → 278 | 323 → 304 | 384 → 345 | 401 → 385 |

The candidate reduced mean and tail TTFT on the 50 ms staggered schedule in both pairs. The burst comparison changed direction. Baseline C1 differed substantially between boots. Do not use the fixed offline batch speedup as an HTTP performance claim.

All 320 MMLU prompts had 335–2000 input tokens. Scores for pair 1 were 252/320 vs 247/320; five baseline errors became correct, and ten correct answers became errors. For pair 2, 253/320 vs 243/320, four gains and fourteen losses. The baseline itself changed 14 predictions between boots; the candidate changed 12. This is a repeatable aggregate warning on a small subset rather than proof of a general quality regression. Routing and scheduler variation remain confounders. This result does not justify a default-on performance PR without further quality diagnosis.

A fifth, instrumented candidate boot recorded host timestamps at model layer 3 in steps with max_query_len > 1. scheduler.py aligns those events with client request windows. Across four measured waves per schedule it accounted for all prompt tokens. The dense branch handled 8192/8192 at C1, 12288/65536 (18.75%) for the burst, and 8192/65536 (12.5%) for the staggered schedule. Remaining prompt tokens were scheduled alongside decode rows and fell back. These counts characterize this separate diagnostic run, not the exact batch composition of the timed boots. The burst produced pure-prefill first steps of one or two requests, followed by mixed steps of six or seven new requests. The baseline offline test that only requested one output token did not reproduce this decode overlap.

For the diagnostic replay, apply scheduler.patch on top of the earlier candidate.py as diag-model.py and run run-diag.sh bd. The scheduler instrumentation is excluded from all performance comparisons.

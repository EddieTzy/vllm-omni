# Paged FA2 on RTX PRO 6000 for fully visible Qwen4 QSA prefill

The attention indexer normally selects 512 complete groups of four tokens plus the open group. Through 2048 tokens this covers every causally visible token. The SM120 candidate uses paged FA2 on the eligible prefill tail while the original sparse kernel processes the leading decode rows. It preserves the indexer and writes to the same KV cache. When an existing decode exceeds the budget, the final variant checks the CPU upper bounds of the prefill requests only. A longer prefill request sends the entire tail down the stock path. A fresh prompt and a cached-prefix extension both use the full context length for eligibility.

The final patch is scoped to SM120, TP1, BF16 main KV, 256-dimensional heads, causal attention, no speculator, a compatible page size and an available FA2 implementation. The existing FlashInfer, HiSparse and NVFP4 paths keep their own dispatch. The final patch requires at least two requests in the step and 512 scheduled prefill tokens in total. An isolated active request falls back. All HTTP measurements use the official FP8 weights, no prefix cache, temperature zero, max model length 4096, up to eight active sequences, one replica, and the pinned runtime from the parent directory. Client and server run on the same host.

## Reproduction

Use fresh directories and output files because the client appends observations. Recreate the weight and compile-cache mounts named in the service scripts. Patch the pinned image's vllm/models/qwen4_exp/nvidia/qsa.py separately for each variant, saving the resulting full module in the experiment directory under the filename specified below.

- initial.patch produces candidate.py for run.sh. Its whole-step maximum includes decode rows; a long decode can prevent an otherwise eligible prefill. The independent service start order was B1, A1, A2, B2. A is stock and B is the candidate. Each workload has 16 waves, the first two excluded.
- paired-diagnostic.patch produces paired-layer.py for paired-run.sh. Both arms use the same engine and weights. Each entire wave drains before changing a host-side switch in the metadata builder. The order alternates AB/BA by pair. Pair zero is a diagnostic warmup. The other 20 pairs per workload contribute timings. coverage.tsv records warmup scheduling metadata; its rows can include repeated builder calls.
- candidate.patch produces clean.py for clean-run.sh. This final version has no per-wave switch, explicit softmax scale and an availability guard and a fallback for an isolated request. Run with b3 a3 a4 b4 to collect independent candidate and baseline restarts. Per-workload metrics exclude the first two waves. natural.py is a separate mixed-length synthetic ledger retrieval test with actual English text and up to 32 output tokens.
- upstream-main.patch ports the additions to upstream main at 13148496dec6. Source application was checked against that revision. End-to-end GPU timing uses the pinned image at f247de72b.

report.py emits request-level TTFT (first nonempty streamed text), average end-to-end duration and generated tokens per second. Throughput divides output tokens by the sum of wave durations from first send to last completion, including interarrival gaps. It is specific to each arrival pattern. The paired interval uses 5,000 paired bootstrap samples with the wave as the unit; it does not account for between-boot variation. Check the separate process results as well.

Related upstream proposals cover ROCm and paged FA3 on Hopper. The Hopper proposal also handles mixed batches. The SM120 contribution is the FA2 device path and its evaluation. The records here are for the vanilla vLLM text runtime.

- https://github.com/vllm-project/vllm/pull/68250
- https://github.com/vllm-project/vllm/pull/69158

## Same-process replay

The diagnostic version allowed isolated requests to enter FA2. At C1, mean TTFT changed from 123.9 to 128.9 ms, with a paired 95% interval spanning both directions. The final production candidate therefore keeps the stock path when only one request is active. In C8, 2048-token simultaneous arrivals, average TTFT was 533.5 to 480.4 ms (18/20 faster pairs, 9.95% decrease, bootstrap interval 7.40–12.30%). P95 was 603.7 to 537.8 ms and output throughput 98.6 to 108.9 tok/s. With arrivals spaced 50 ms apart, mean TTFT decreased 4.0% (interval 0.2–7.6%). With varying input lengths and 25 ms gaps, it decreased 0.7% (interval −4.6 to +5.9%) and P95 increased from 366.4 to 390.4 ms. The eight-token completions on random token IDs can change between attention implementations. The fixed-batch MMLU results in the adjacent directory and the natural-text tests provide separate quality checks.

In the previous whole-step-budget implementation, mean C8 burst TTFT decreased by 4.3% and 5.0% in its two independent boot pairs. A warmup of the subsequent mixed-aware version logged a typical burst step with one decode and 14,336 prefill tokens. That decode had already advanced the batch-wide maximum to 2049. The final implementation can route those seven 2048-token prompts to FA2 independently.
## Final patch, independent server boots

Pairs 3 and 4 have opposite startup order. Each row reports 14 measured waves per boot after two warmups. TTFT columns are in ms and output throughput is in generated tokens/s.

| Workload | Pair | Mean TTFT A → B | P95 TTFT A → B | Mean end-to-end A → B | Output tokens/s A → B |
|---|---:|---:|---:|---:|---:|
| single | 3 | 124.4 → 112.1 (-9.9%) | 141.2 → 123.7 (-12.4%) | 166.7 → 154.1 (-7.6%) | 48.0 → 51.9 (+8.2%) |
| single | 4 | 113.5 → 110.4 (-2.7%) | 118.4 → 114.2 (-3.5%) | 155.6 → 152.4 (-2.1%) | 51.4 → 52.5 (+2.1%) |
| burst | 3 | 530.1 → 472.9 (-10.8%) | 601.7 → 539.0 (-10.4%) | 641.7 → 578.5 (-9.8%) | 99.4 → 110.2 (+10.9%) |
| burst | 4 | 522.6 → 464.0 (-11.2%) | 572.5 → 518.1 (-9.5%) | 636.5 → 571.7 (-10.2%) | 100.2 → 111.5 (+11.3%) |
| staggered | 3 | 289.6 → 270.7 (-6.5%) | 383.0 → 359.5 (-6.2%) | 504.4 → 454.3 (-9.9%) | 92.2 → 99.3 (+7.8%) |
| staggered | 4 | 283.6 → 263.3 (-7.1%) | 346.9 → 345.1 (-0.5%) | 493.8 → 448.0 (-9.3%) | 93.5 → 100.2 (+7.2%) |
| unequal | 3 | 285.8 → 266.7 (-6.7%) | 363.3 → 337.0 (-7.2%) | 407.5 → 380.0 (-6.7%) | 127.5 → 134.8 (+5.7%) |
| unequal | 4 | 294.4 → 264.9 (-10.0%) | 370.2 → 336.2 (-9.2%) | 414.4 → 377.1 (-9.0%) | 125.7 → 135.7 (+7.9%) |
| c4-32out | 3 | 243.8 → 234.3 (-3.9%) | 275.8 → 254.1 (-7.9%) | 536.9 → 522.1 (-2.8%) | 237.1 → 243.7 (+2.8%) |
| c4-32out | 4 | 237.7 → 231.5 (-2.6%) | 282.1 → 255.7 (-9.4%) | 524.6 → 518.7 (-1.1%) | 242.2 → 245.2 (+1.3%) |
| long-control | 3 | 107.5 → 108.7 (+1.1%) | 110.8 → 114.6 (+3.4%) | 149.8 → 150.9 (+0.7%) | 53.4 → 53.0 (-0.7%) |
| long-control | 4 | 115.6 → 109.5 (-5.3%) | 119.8 → 113.6 (-5.2%) | 157.7 → 151.7 (-3.8%) | 50.7 → 52.7 (+4.0%) |

The retrieval smoke test uses eight different English prompts (1287–2733 tokens) rotated through 12 waves. Its score counts responses containing the target word within 32 generated tokens. Repeated requests are not independent questions.

- Pair 3: 83/96 → 82/96 successful responses. Mean TTFT 353.7 → 355.0 ms.
- Pair 4: 86/96 → 84/96 successful responses. Mean TTFT 344.4 → 351.0 ms.

Nine real metadata-builder cases passed. A separate GPU test called the attention implementation with two decode rows (contexts 2400 and 2053) and three prefill rows (520/700/763 queries, contexts 2048/1421/763), using randomly permuted KV pages. The two decode outputs were bit-identical. Across the prefill outputs, relative RMS difference was 0.171% and maximum absolute difference 0.00390625. mixed-operator.pt.trace.json.gz is the post-warmup operator-only Perfetto trace of this test; the parent traces directory has full-model offline traces.

The reproducible target is concurrent short-context prefill near the selection budget. At C8 burst, both independent pairs reduced mean TTFT by about 11% and increased output throughput by about 11%. At C4 with 32 output tokens the throughput gain was 1.3–2.8%. With some contexts over budget the English retrieval smoke test showed no mean TTFT gain. The single-request control is stock in the final patch, so the timing changes there illustrate boot variation. The first fixed 320-item MMLU cohort lost six correct answers, the 240-item active holdout gained four. This evidence supports a hardware- and workload-scoped proposal with the numerical results disclosed. It does not establish unchanged model quality or a benefit on all traffic.

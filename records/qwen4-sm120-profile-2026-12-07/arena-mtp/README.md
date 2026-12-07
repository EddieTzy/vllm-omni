# Qwen4 MTP on Arena first turns, SM120

TP1, Qwen4-35B-A3B-FP8, RTX PRO 6000 Blackwell Server Edition. Main wheel 6c22c50e2. One clean service startup per configuration, MTP first (two speculative tokens, same checkpoint), then speculation off. Other settings identical: greedy text chat, prefix cache enabled and salted by concurrency, max model length 8192, max sequences 32, GPU allocation .85, 2048-token output cap, no minimum. Closed-loop HTTP. See ../arena-main/sample.py and dataset revision in that record. No filtering by input or response length. C1 uses 16 prompts, C4/C16 the same 64. Profiling was off for HTTP timing.

report.py reads HTTP rows with usage, finish reason and SHA-256 of the returned reasoning/answer text, plus deltas of HTTP /metrics counters around each workload. TPOT is the median across requests of (request completion minus first nonempty token time)/(output tokens minus one). Speculative tokens can be delivered in bursts. TPOT does not measure the timing of each individual token. Accepted per round excludes the target model's token. Position-specific acceptance uses all request-rounds as the denominator.

The MTP C16 trace on an independent stream of the same real requests captured 27 annotated target passes, 16 requests and 48 target positions per pass. In those windows the two routed expert projections represent 36.17% + 17.12% of summed GPU kernel time, and the GDN post-convolution MTP kernel 8.32%. These are shares of summed kernel durations and can include overlap. The rank-0 trace is in traces/.

Reproduction: generate prompts.json using the sibling sample script. run.sh mtp stock yields the timed requests and a separate trace. For separate phase timing, run prepare_diag.py against the original wheel's vllm/v1/worker/gpu/model_runner.py and run diag.sh mtp. This diagnostic uses CUDA stream events and a short 256-output-token cap to gather repeated steady decode steps at target width 3 per request; its samples are excluded from the HTTP benchmark.

| Clients | Output tok/s off → K2 | Median request TPOT ms off → K2 | Median TTFT ms off → K2 | Mean request seconds off → K2 | Accepted draft tokens / round |
|---|---|---|---|---|---|
| 1 | 169.36 → 230.39 | 5.816 → 4.344 | 36.0 → 43.2 | 8.10 → 5.99 | 1.099 |
| 4 | 436.17 → 528.66 | 8.923 → 7.352 | 52.0 → 67.1 | 11.59 → 9.40 | 1.111 |
| 16 | 790.28 → 1015.76 | 18.634 → 14.147 | 148.4 → 97.1 | 23.61 → 18.43 | 1.104 |

A separate stage timing sampled 64 steady steps per concurrency using CUDA stream events. Median times (target forward, intervening work including token selection, proposer covering both draft steps) were (6.471, 0.773, 1.783) ms at C1, (12.357, 0.833, 2.019) ms at C4 and (24.858, 0.943, 2.533) ms at C16. Events were synchronized at proposer completion during the diagnostic only. No K1 comparison.

All request IDs and input lengths match across arms. Complete generated-text hashes differed for every matched request; some completion lengths and stop reasons differ, independently of the fixed input workload. No quality or exact-generation claim. One startup pair, MTP first, so treat the performance figures as exploratory. No new optimization or upstream PR in this measurement.

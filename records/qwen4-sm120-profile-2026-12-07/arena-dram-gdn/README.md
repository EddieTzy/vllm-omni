# SM120 cold DRAM reads and GDN recurrent state traffic

Qwen4-35B-A3B-FP8, RTX PRO 6000 Blackwell Server Edition, main 6c22c50e2. The first experiment uses the physical Arena C16 route samples from ../arena-moe-routes. Nine actual (step,layer) pairs span the ordered active-expert distribution across 960 observations; each has 128 assignments. Replay fixes synthetic FP8 weights and activations, uses the stock alignment of 128, and measures DRAM on cold caches with Nsight Compute. Copy decode-routes.npz from the sibling record before running run.sh. analyze.py parses the raw CSV (decimal MB).

Once per distinct expert, a full dense FP8 weight read is N*K bytes for that projection. Under the cold-cache assumption, subtracting that footprint from measured traffic gives an upper bound on possible duplicate weight reads. The remainder also includes activations, scales and other traffic. It is not a measurement of duplicate loads.

| Projection | Active expert range | Single weight sweep as % of measured reads (median) | Remaining read traffic range |
|---|---:|---:|---:|
| FC1 | 12–98 | 88.17% | 11.82–11.96% |
| FC2 | 12–98 | 93.35% | 6.64–6.84% |

No evidence of a second full expert weight read from DRAM; this bounds DRAM traffic, not on-chip transactions. It does not bound gain from changing precision, scheduling, or expert reuse across requests/steps.

A separate diagnostic used the main packed GDN recurrent decode kernel and changed only the state load/store cache modifiers to .cg/.cs. The Qwen4 geometry is 16 key heads, 32 value heads, K=V=128 and FP32 recurrent state. BF16 QKV inputs use synthetic values and randomized valid state indices. Separate state banks cover at least 256 MiB of accessed state per rotation; compare graph replay with ABBA timing. This is an operator-only comparison. All tested batches matched output and full state bitwise after 32 successive updates of one bank. The benchmark does not measure the cache effect on adjacent model kernels.

| Active rows | Original µs | Streaming µs | Duration change |
|---|---:|---:|---:|
| 1 | 6.85 | 6.48 | -5.35% |
| 4 | 14.52 | 14.01 | -3.47% |
| 8 | 23.29 | 22.51 | -3.32% |
| 16 | 45.56 | 45.83 | +0.59% |
| 32 | 95.88 | 94.42 | -1.53% |

C16 normal chat had 6.10% of summed decode kernel duration in the recurrence; this C16 microbenchmark does not support an end-to-end experiment for the cache hint. No new upstream PR. gdn.py and profile-gdn.py run in q4-main:6c22c50e with this directory mounted as /work. Perfetto trace is a separate B16 graph replay; ncu-report.ncu-rep contains the 18 expert GEMM launches.

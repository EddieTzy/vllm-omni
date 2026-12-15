# Higgs v2 C1 controlled recheck

32 prompts per pair; pair 1 base then candidate, pair 2 candidate then base. PCM and WAV alternate; pair 2 uses the remaining 32 corpus entries and reverses mode order. Exclude four warmup requests from each arm. Compare matching prompt and mode. No profiler in service timings.

| Pair | Mode | N/arm | PCM matches | Audio seconds/arm | Mean E2E base / candidate (s) | E2E change | P95 base / candidate (s) | Audio seconds / request-time second base / candidate |
|---|---|---:|---:|---:|---|---:|---|---|
| 1 | pcm | 16 | 16/16 | 58.88 | 2.2662 / 2.4917 | +9.95% | 4.4125 / 4.5142 | 1.6239 / 1.4769 |
| 1 | wav | 16 | 16/16 | 72.12 | 2.7290 / 3.0067 | +10.17% | 3.7945 / 4.4480 | 1.6517 / 1.4992 |
| 2 | pcm | 16 | 16/16 | 75.44 | 3.0413 / 3.0274 | -0.46% | 4.1920 / 4.2478 | 1.5503 / 1.5574 |
| 2 | wav | 16 | 16/16 | 64.24 | 2.6195 / 2.5829 | -1.40% | 4.6377 / 4.0556 | 1.5327 / 1.5544 |

PCM hashes match in 64/64 formal prompt pairs.

P95 uses nearest rank within each 16-request mode group. Audio/time above excludes inter-request client gaps and is not identical to the earlier whole-benchmark throughput metric.

## Stage attribution and decision

All four service logs contain 36 OmniTiming entries, matching four warmups plus 32 measured requests. Stage 0 mean seconds, baseline/candidate: pair 1 PCM 2.2350/2.4581, WAV 2.6981/2.9731; pair 2 PCM 3.0088/2.9931, WAV 2.5844/2.5456. Stage 1 mean changes are about 2 ms and do not explain pair 1's 0.23–0.28 s mean request difference. These log durations are rounded to 0.01 s.

The controlled recheck excludes audio length and PCM differences as the cause. Pair 1 shows a slowdown, while pair 2 slightly improves: it does not establish that C1 is regression-free. Two independent launches per arm are insufficient to distinguish run variation from a smaller routing-related overhead. No operator-level causal attribution has been collected in this recheck. Keep the performance PR in draft status until this is resolved and the sustained-concurrency workload's quality comparison is complete. No upstream PR was created in this recheck.

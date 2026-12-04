# Stable Audio 3 request-batch scaling

One RTX PRO 6000 Blackwell 96 GB, one worker, medium-base, eager BF16 DiT, 6-second stereo WAVs. All HTTP requests in a wave have matching duration, step count and guidance 7. Four prompts rotate, seed 42+i per client. The same experimental code as implementation 2cdefab is used. Engine max_num_seqs=128 and request_batch_max_wait_ms=25 for both main boots. The model builds a full request batch on admission and returns every row after all steps and per-row decode. Per-step admission is outside this experiment.

For each client count C, the client sends four independent waves and drains each wave. The first wave is warmup; three measured waves remain. Jobs at different C run in increasing order within one boot per step count. Throughput is total generated audio seconds divided by summed wave duration from first HTTP send to last complete WAV. P50/P95 summarize individual HTTP request wall times. Peak allocated is the highest PyTorch allocated memory observed in a model forward within the three measured waves. C is the client wave size; B is the actual request count in one pipeline call before CFG. All responses pass 44.1 kHz, stereo, 6-second WAV checks. Quality at higher B has not been equated to the earlier B2 validation.

| Steps | C | Audio s/s | HTTP P50 s | HTTP P95 s | P50 RTF | Median wave s | Observed B (min–max) | Peak alloc GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 20.28 | 0.291 | 0.304 | 0.049 | 0.291 | 1–1 | 5.01 |
| 8 | 2 | 38.90 | 0.302 | 0.324 | 0.050 | 0.302 | 2–2 | 5.02 |
| 8 | 4 | 67.71 | 0.350 | 0.361 | 0.058 | 0.352 | 4–4 | 5.03 |
| 8 | 8 | 83.59 | 0.570 | 0.575 | 0.095 | 0.575 | 8–8 | 5.11 |
| 8 | 16 | 89.91 | 1.064 | 1.077 | 0.177 | 1.073 | 16–16 | 5.29 |
| 8 | 32 | 91.96 | 2.072 | 2.096 | 0.345 | 2.093 | 32–32 | 5.62 |
| 8 | 64 | 92.32 | 4.044 | 4.348 | 0.674 | 4.062 | 4–60 | 6.21 |
| 8 | 128 | 84.05 | 9.107 | 9.211 | 1.518 | 9.197 | 1–127 | 7.62 |
| 50 | 1 | 3.78 | 1.540 | 1.674 | 0.257 | 1.540 | 1–1 | 5.01 |
| 50 | 2 | 7.63 | 1.586 | 1.593 | 0.264 | 1.586 | 2–2 | 5.02 |
| 50 | 4 | 15.26 | 1.565 | 1.591 | 0.261 | 1.567 | 4–4 | 5.03 |
| 50 | 8 | 19.19 | 2.498 | 2.511 | 0.416 | 2.501 | 8–8 | 5.11 |
| 50 | 16 | 20.72 | 4.616 | 4.673 | 0.769 | 4.623 | 16–16 | 5.29 |
| 50 | 32 | 20.59 | 9.255 | 9.945 | 1.543 | 9.271 | 2–32 | 5.62 |
| 50 | 64 | 19.47 | 19.643 | 19.865 | 3.274 | 19.671 | 3–64 | 6.29 |
| 50 | 128 | 18.45 | 41.491 | 41.917 | 6.915 | 41.551 | 1–127 | 7.62 |

## Late arrival

For each service boot, two compatible 50-step requests started together and a third was submitted 350 ms later. Wall clocks from client and worker use the same host monotonic clock.

- http-50.log: calls [2, 1]; the third send was 0.340 s after first entry, 1.205 s before the first call ended; second call entered 0.009 s after first exit.
- http-8.log: calls [2, 1]; the third send was 0.340 s after first entry, 1.346 s before the first call ended; second call entered 0.013 s after first exit.

## Already queued requests

Separate boot. While processing one 50-step request, send C=64/128 after 250 ms so waiting requests have time to reach the scheduler. These waves expressly test formation of large batches. Their extra queue time is excluded from the main table. Each layout shows how the worker divided one wave.

- 8 steps, C64, repetition 1: [64], peak allocated 6.29 GiB.
- 8 steps, C64, repetition 2: [64], peak allocated 6.30 GiB.
- 8 steps, C128, repetition 1: [128], peak allocated 7.65 GiB.
- 8 steps, C128, repetition 2: [128], peak allocated 7.65 GiB.
- 50 steps, C64, repetition 1: [64], peak allocated 6.30 GiB.
- 50 steps, C64, repetition 2: [64], peak allocated 6.30 GiB.
- 50 steps, C128, repetition 1: [128], peak allocated 7.65 GiB.
- 50 steps, C128, repetition 2: [128], peak allocated 7.65 GiB.

The Perfetto trace records a separately profiled DiT forward; profiling took place after the timed runs. The archived scripts retain the original pinned container, model and mount layout. Use serve.sh 128 8 and serve.sh 128 50 for the two main boots, then run analyze.py. For backlog and profiler runs use their own directories.

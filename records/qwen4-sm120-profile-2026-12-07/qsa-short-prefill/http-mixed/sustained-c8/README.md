# Sustained C8 with variable request lengths

One RTX PRO 6000 and one HTTP service using the same image, weights and final SM120 QSA patch as the parent experiment. Four independent starts in A1/B1/B2/A2 order. A is stock. Each of eight clients immediately submits a replacement request when its previous response finishes. The server chooses its own execution batches. There is no barrier between groups of eight and no delay between a completion and the next submission.

Each process serves two independent 192-request workloads. Each request draws its input length uniformly from 256–2048 or 256–3072, and its forced generation length uniformly from 16–64. The seed and random prompt IDs are replayed for every arm. These are synthetic closed-loop workloads. They measure a service at a fixed client population, not the arrival distribution or language quality of production traffic.

TTFT is time to the first nonempty streamed text. TTFT and end-to-end latency use request IDs 24–175. Throughput counts completions and their returned output tokens within the wall-clock interval from submitting request 24 to submitting request 176; this excludes startup and drain. Mean client concurrency is the sum of the overlapping request durations divided by the measurement interval. A subtractive change in latency is an improvement. The results do not measure pure decode speed.

To reproduce, put the benchmark scripts in a fresh directory on the GPU host with the weight, compile-cache and clean.py mounts specified in run.sh. Run bash run.sh acont1 bcont1 bcont2 acont2. Generate summary.jsonl with python3 report.py, then run python3 compare.py. Per-request output files open exclusively to prevent accidental mixing of runs.
| Input tokens | Pair | Mean TTFT (ms) | P95 TTFT (ms) | Mean end-to-end (ms) | Output tok/s | Requests/s |
|---|---|---:|---:|---:|---:|---:|
| 256–2048 | 1 | 166.32 → 179.71 (+8.1%) | 256.24 → 297.94 (+16.3%) | 1239.41 → 1316.61 (+6.2%) | 264.47 → 249.45 (-5.7%) | 6.56 → 6.19 (-5.7%) |
| 256–2048 | 2 | 183.00 → 189.56 (+3.6%) | 316.74 → 317.64 (+0.3%) | 1331.95 → 1371.34 (+3.0%) | 245.39 → 239.70 (-2.3%) | 6.09 → 5.95 (-2.3%) |
| 256–3072 | 1 | 184.76 → 185.59 (+0.4%) | 295.74 → 286.64 (-3.1%) | 1289.06 → 1292.49 (+0.3%) | 252.25 → 251.88 (-0.1%) | 6.20 → 6.19 (-0.1%) |
| 256–3072 | 2 | 195.07 → 181.16 (-7.1%) | 298.10 → 304.94 (+2.3%) | 1341.26 → 1270.38 (-5.3%) | 242.04 → 255.94 (+5.7%) | 5.95 → 6.29 (+5.7%) |
Steady-state concurrency range: 7.9996032131417465 7.999696177169037

# Stable Audio 3 with staggered, mixed-duration arrivals

One RTX PRO 6000 Blackwell Server Edition, one worker, medium-base, 8 denoising steps, guidance 7. Both arms use the same request-batch implementation and RoPE code. Only the engine limit differs (1 or 8 rows, configured batch wait 25 ms). Workloads, seeds and prompts are paired. Four prompts rotate. Each group drains before the next group starts. Poisson interarrival intervals are sampled in advance. The rate below is the nominal arrival rate, not a concurrency limit.

Each cell has 3 repetitions of 24 timed HTTP requests per arm. Presets randomly interleave 6, 10, 15 and 30 seconds. Fractional groups use 24 distinct requested durations on a 0.1 s grid between 5 and 30 seconds. A valid response is a complete stereo WAV at 44.1 kHz with the exact requested sample count, rounded down. No audio-quality comparison was performed for these runs.

Audio s/s is total output duration divided by the sum of group makespans, including interarrival gaps. Mean RTF is the unweighted mean of each request's HTTP latency / requested duration. Latencies measure send to receipt of the complete WAV. Multirow is the number of requests that ran with at least one other request, as measured at pipeline forward. Each measured multirow call was checked for equal requested durations.

| Durations | Offered req/s | Audio s/s, cap 1 → 8 | Change | Mean latency, s | P95 latency, s | Mean RTF | Multirow requests, cap 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fractional | 2 | 32.89 → 31.99 | -2.7% | 1.12 → 1.37 | 3.16 → 4.23 | 0.078 → 0.097 | 0/72 |
| fractional | 8 | 42.62 → 41.32 | -3.0% | 3.81 → 4.04 | 6.95 → 7.29 | 0.271 → 0.286 | 0/72 |
| presets | 2 | 32.68 → 33.55 | +2.7% | 0.81 → 0.71 | 1.51 → 1.42 | 0.075 → 0.065 | 6/72 |
| presets | 8 | 41.51 → 47.52 | +14.5% | 3.51 → 2.92 | 6.29 → 5.18 | 0.314 → 0.260 | 17/72 |

## Run order and first-boot anomaly

Boot order was a1 (cap 1), b1 (cap 8), b2 (cap 8), a2 (cap 1), a3 (cap 1), b32 (cap 8). Each boot warmed up once at each preset duration. Boots ending in 2 ran repetition 1; the others ran repetitions 0 and 2. On the first post-restart boot, the first fractional group took 66.8 s for cap 1 and 11.3 s for cap 8. The worker logged FlashInfer autotuning. We replayed the complete a1 workload as a3 after both arms had seen all shapes. The analogous first-seen fractional group on b2 took 50.9 s vs 15.4 s on the subsequent a2. We therefore also replayed the complete b2 workload as b32 after every shape had been seen. The table uses b1/b32 vs a2/a3. Original a1 and b2 measurements are retained. Differences between boots can include warm-cache and clock effects. Check the three paired group spans in summary.json before interpreting small changes.

## Evidence

- requests.json fixes request order, relative arrival times, durations and seeds.
- http-*.log and calls.jsonl contain HTTP timings and measured pipeline calls on a shared monotonic clock; a1 logged null seeds because the HTTP path sets a Generator. The measured boots record the Generator's initial seed.
- analyze.py verifies attribution using the request interval and seed. Run it in this directory to regenerate summary.json and mixed.perfetto.json.gz.
- The Perfetto file contains client and worker host-clock spans for the four measured boots. Operator-level GPU traces from earlier fixed-duration experiments are in the parent directories.
- serve.sh is the original benchmark-machine launcher. It expects the pinned Docker image, existing weights, runtime checkout and model overlays from the prior experiments in this branch.

# CosyVoice3 streaming HiFT with staggered arrivals

The baseline codec SHA-256 was 9614b5cd403e143726e53b1c2a1c2a040db04d038fb606156679616a96aa492c. The patch codec came from d5b6467350fc36861d60c0d52752cff012d02d43. The runtime image and driver matched the fixed-wave experiment recorded in the parent directory. A single RTX PRO 6000 Blackwell served the same 64 interleaved English and Chinese SeedTTS prompts for each load. Stage 0 and Stage 1 limits were 64 and 8. Each fresh boot ran the 2 req/s schedule and then the 4 req/s schedule, with eight warmup requests per measurement. The four boots ran in base, patch, patch, base order. A separate instrumented boot of the patch counted nonempty HiFT inference calls during the two measured windows.

The first request starts immediately. The 63 gaps span 38.34 and 19.17 seconds (realized rates 1.64 and 3.29 req/s). Exponential interarrival times use Python random.Random(11375). Each request launches at its scheduled time, regardless of how many earlier requests are still running. Speech generation uses the original serving protocol without a per-request sampling seed, so audio duration can vary across boots. Throughput includes idle time between arrivals and the final drain.

| Offered req/s | Audio s/wall s | Mean request RTF | First PCM P95 (s) | Mean E2E (s) | Multi-row HiFT calls in diagnostic |
|---:|---:|---:|---:|---:|---:|
| 2 | 11.300 → 11.214 (-0.8%) | 0.163 → 0.165 (+1.2%) | 0.663 → 0.711 (+7.2%) | 1.123 → 1.129 (+0.5%) | 2/281 (0.7%) |
| 4 | 20.703 → 20.758 (+0.3%) | 0.542 → 0.502 (-7.4%) | 1.825 → 1.675 (-8.2%) | 3.645 → 3.373 (-7.4%) | 49/230 (21.3%) |

At 4 offered requests/s both boot pairs showed lower mean request RTF and first-PCM P95. Throughput differed by +0.3% averaged across boots. At 2 offered requests/s the patch produced two multi-row calls and the average first-PCM P95 rose by 48 ms. These traces establish that compatible calls occur with staggered arrivals. The fixed-wave C16 throughput gain should not be generalized to these arrival rates.

Each cell averages two boot-level metrics per arm. The diagnostic counts calls with at least two rows. Warmup and diagnostic timings are excluded from the performance measurements.

| Offered req/s | Boot | Audio s/wall s | Mean RTF | First PCM P95 (s) | Mean E2E (s) |
|---:|:---|---:|---:|---:|---:|
| 2 | A1 | 11.311 | 0.160 | 0.654 | 1.093 |
| 2 | B1 | 11.348 | 0.166 | 0.748 | 1.153 |
| 2 | B2 | 11.081 | 0.164 | 0.673 | 1.104 |
| 2 | A2 | 11.289 | 0.167 | 0.672 | 1.154 |
| 4 | A1 | 20.852 | 0.553 | 1.935 | 3.760 |
| 4 | B1 | 20.982 | 0.510 | 1.744 | 3.451 |
| 4 | B2 | 20.533 | 0.493 | 1.605 | 3.295 |
| 4 | A2 | 20.555 | 0.531 | 1.715 | 3.529 |

The schedules, timing client and summary JSON accompany this report. The client reads /ref.wav and writes under /data/results/. Run the following command for each boot and rate with a unique label.

    python client.py --port 18988 --label "$BOOT-r$RATE" --corpus ../public-corpus.json --schedule "arrivals-$RATE.json" --omit-request-seed --request-timeout 360

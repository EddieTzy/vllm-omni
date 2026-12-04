# Stable Audio 3 compatible request batching

Implementation 2cdefab on the RoPE branch (75c1606). C2 HTTP on one RTX PRO 6000 Blackwell 96 GB, BF16 DiT, eager, medium-base, guidance 7. One prompt requested jazz (seed 42), the other heavy metal (seed 817). Each requested 6 seconds. Compatible default sampler requests share conditioning and a full denoising loop; initial noise uses one generator per request and the SAME decoder runs per row under its own RNG. Admission keys distinguish audio windows, effective guidance and sampler. Other samplers receive an individual scheduling key.

| Steps | Both WAVs delivered, median (B1 → B2) | Throughput in audio s/s | Time to first complete WAV | Per-request median RTF |
|---|---:|---:|---:|---:|
| 8 | 0.573 → 0.293 s | 20.89 → 40.89 | 0.289 → 0.293 s | 0.071 → 0.048 |
| 50 | 3.129 → 1.509 s | 3.85 → 7.86 | 1.568 → 1.508 s | 0.386 → 0.251 |

Client requests are offset by 4 ms with order alternated. Baseline max_num_seqs=1, candidate max_num_seqs=2 with request_batch_max_wait_ms=25. Both arms include RoPE. Tests first ran B1/B2 in candidate/baseline/baseline/candidate boot order using a prototype that handled mixed durations in the worker; final code applies the compatibility key before scheduling. Final candidate ran in two subsequent independent boots. Table compares the same two baseline boots a1/a2 against final c1/c2. Each arm and shape has 8 measured pairs (4 per boot); warmups, reversed-order checks, seed and mixed-duration probes are excluded. audio s/s = total generated seconds / sum of pair wall times. Equal-length waves with prompt arrival differences under 25 ms were tested. Low-load latency with wait enabled, quality over a larger prompt set, long clips, and B>2 require additional evidence.

The separate warmed forward traces observed latent inputs [1,256,65] and [2,256,65] respectively before CFG duplication. Open baseline.json.gz and candidate.json.gz in Perfetto. memory.txt reports request-local peak CUDA allocation and reservation in bytes. The first line per boot is the engine dummy run. No profiles were taken during timing.

Per-arm outputs were byte-identical under submission-order reversal in both final boots. Changing only the metal seed left the jazz WAV byte-identical. Mixed 6 s and 7 s requests were served separately and matched both serial hashes. Same-request WAVs across B1 versus B2 differed. Sample-wise PCM correlation for jazz/metal was 0.941/0.964 at 8 steps, 0.758/0.919 at 50 steps. This measures waveform similarity and does not establish perceptual equivalence. Listening files a1-warm-* (serial) and c1-warm-* (final batch) contain both prompts. Regression suite: 17 passed, including the new admission-key test.

Raw HTTP records contain per-request IDs within each pair, timestamps, seeds and hashes; batch-sizes.json contains actual prompts observed per pipeline call. Run python analyze.py here to reproduce the numbers and assertions. The client and deployment scripts retain the experiment host's original mount layout. The candidate pipeline is the model file at 2cdefab with a diagnostic SA3_ROWS print after parsing prompts. Baseline is the parent pipeline with the same print. Both mount the tested RoPE transformer. For final startup use the registry at 2cdefab.

[Expanded validation: partner isolation, CLAP, listening samples and sparse C1 latency](validation/README.md)

[HTTP concurrency sweep to C128, true batch sizes, late arrivals, memory and Perfetto](scaling/README.md)

# Higgs Audio v2 MRv2 device delay state

A is routing reuse (4e0bd6a45c60fcab31c625fc99633266baf0c80a, #12335). B adds GPU-resident delay state (ddd37c1f8b64247acf718c4520254cb3125b2761). This is the whole B change on top of A. No additional sampler fusion. CUDA checks passed 45 tests.

Four service boots in A/B/B/A order, 16 warm-ups per boot, then C32 (128) and C1 (32), non-streaming WAV only. SeedTTS 32 English and 32 Chinese prompts with offset rotated in the second pair. Continuous replacement and drain. Run python analyze.py to regenerate results.txt. Metrics are arithmetic means across boots including the two per-boot P95s.

|Load|Audio seconds/s|Mean latency s|P95 s|Mean RTF|
|---|---:|---:|---:|---:|
|C32|28.72 → 37.35|4.136 → 3.167|6.209 → 4.587|0.989 → 0.757|
|C1|1.691 → 1.649|2.497 → 2.498|3.772 → 3.500|0.597 → 0.611|

C32 +30.0% with substantial between-boot variation (+18.2%, +41.9%). C1 throughput -2.5% with similar completion time and 2.2% shorter audio. No first-audio or playback claim.

All 640 measured outputs scored. C32 English WER changed from 8/1400 to 9/1400 and Chinese CER from 85/2352 to 75/2352. Prompt-only bootstrap intervals for both deltas include zero. They exclude boot variance. Sampling was uncontrolled and no paired PCM hashes matched. This does not establish equivalence. SciPy warned about the installed NumPy version during scoring.

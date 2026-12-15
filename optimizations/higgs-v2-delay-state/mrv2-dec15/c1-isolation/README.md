# Higgs Audio v2 streaming C1 isolation

Follow-up to the [four-boot comparison](../streaming/). Same RTX PRO 6000, service settings, corpus, codec and #12340 alignment adapter in both arms. No standalone main benchmark.

A is #12335 (4e0bd6a45c60fcab31c625fc99633266baf0c80a). B adds the MRv2 device delay state (c88f411691b4cfc9c56728ad50c75675ade7c1aa). One service, sequential requests only. The diagnostic hook selects the MRv2 sampler, dispatch, publication and mask code at prefill, retaining the same weights and worker. It resets the Talker CUDA default generator once per prompt, using the same seed within a pair. No overlapping requests are safe with this process-global hook. The hook never ships with production code.

To reproduce, prepare ../bstream37/Asrc with A and ./src with B. Put the #12340 stage-input processor in ./src. Run instrument.py once, then use the [streaming launch settings](../streaming/) with ./src on PYTHONPATH, port 19876, the experiment directory mounted as /data/bc1 and the same model and codec mounts. Start with an empty tag and trace directory (no tag file). Run client.py and save stdout as pairs.jsonl. Run analyze.py here to recheck recorded hashes, step counts and timing statistics. historical.py summarizes the original run.

The first two pairs are warm-ups. The remaining 18 pairs use 14 distinct English and Chinese prompts, with extra seeds for indices 27 and 28 because of their earlier transcription errors. The client alternates paired order in balanced blocks. This targeted test is not a quality benchmark or a replacement for the separate service runs.

Each steps file records host monotonic timestamps (ns) on entry/return of the sampler. Sample time excludes the first call. Cadence is time between entries. Outside is the interval from sampler return until the next entry, including any asynchronous work. These are host intervals, not GPU kernel durations. Per-prompt summary fields are tag, PCM equality, step counts, first audio and total seconds, sampler and cadence milliseconds (A then B). Aggregate fields are A, B, relative change (%), paired median difference, bootstrap bounds on mean difference (resampling pairs, without launch variance) and count of lower B values. Audio/s divides total generated duration by summed request time.

check_lengths.py adapts #12340's interleaved stream test to every distinct observed length inferred from the earlier 24 kHz output (25 fps, plus 9 delayed/trimmed rows). It checks synthetic frames for exact offline agreement and context overlap with both same-step and separate EOF. Original raw pre-alignment frames were not captured. This cannot reconstruct a particular bad sample or isolate the performance impact of enabling the fix.

## Results

All 18 measured pairs matched byte-for-byte, including three seeds each on prompts 27 and 28. The original random state was not captured. In the earlier sweep, prompt 27 accounted for 13 additional Chinese edits out of a net increase of 10. Prompt 28 contributed 4 of 5 additional English edits. These observations do not establish why those individual generations failed.

| Metric | A | A+B |
|---|---:|---:|
| First PCM (ms) | 809 | 817 |
| Completion (ms) | 2739 | 2750 |
| RTF | 0.6475 | 0.6493 |
| Audio seconds/s | 1.547 | 1.541 |
| Sampler host time (ms/step) | 2.951 | 2.465 |
| Inter-step interval (ms) | 23.423 | 23.478 |

Sampler calls were faster in every pair. Full-request mean difference +10.5 ms (descriptive paired bootstrap 95% interval −90 to +117 ms). No repeat of the earlier 8.2% throughput loss under these conditions. Previously RTF improved in 29/32 prompts in the first pair of boots but only 1/32 in the second. The switch in direction is consistent with boot or runtime effects, with root cause unresolved.

The CPU check passed 136 lengths x 2 EOF modes. The GPU extension was unavailable in the CPU container and is not needed for the adapter. Both arms used identical #12340 code. No evidence here of a differential alignment error. No comparison with the fix disabled.

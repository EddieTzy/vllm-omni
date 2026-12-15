# Incremental streaming with MRv2 device delay state

This is a stacked comparison. A = routing reuse #12335 at 4e0bd6a45c60fcab31c625fc99633266baf0c80a. B = A plus the delay-state change at ddd37c1f8b64247acf718c4520254cb3125b2761. Both use the same aligned stage-input processor from #12340 at 36eb81d710c19c5f2f34e4dfc6f97a2408e1fa6b. These results cannot establish the gain of B alone on upstream main. The [non-streaming sweep](../) used the same A and B without the alignment change. The final local B candidate c88f411691b4cfc9c56728ad50c75675ade7c1aa shares the constant 2 across host and device repeat checks and adds a cancellation/reuse test. Its correctness checks run without #12340.

## Setup

Single RTX PRO 6000 Blackwell Server Edition 96 GB, vLLM 0.35.0, torch 2.14.0+cu132, Triton 3.8.0. Both stages eager, MRv2, TP1, max sequences 32, no async scheduling, async_chunk enabled. Talker d80c511612b3040ff2877ce3d408747df1739f11, codec 815a03f1b57dcb5ae918db415f22cd0c8a6f0f54. Set the local processor's audio tokenizer path to /data/codec. The only code difference between paired arms is the B optimization. No traffic from other services.

Use the benchmark directory in a scratch copy. Launch a fresh service for each tag A, B, B2, A2. The second pair rotates the prompt order by 32. Each service receives 16 warm-ups followed by C32 (128 measured requests) and C1 (32). Clients replace finished requests immediately until the budget is reached. Prompts are 32 English and 32 Chinese SeedTTS target texts, default voice, no reference audio or per-request seed. Sampling varies across launches.

```sh
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 OMP_NUM_THREADS=4 vllm serve /data/higgs-v2 --omni --deploy-config raw.yaml --port 19874 --host 127.0.0.1 --trust-remote-code
# Second terminal, change tag after each restart
python bench.py A
# After all four runs, use faster-whisper in /data/asr with OpenCC, SciPy, NumPy and jiwer
python score.py > scores.jsonl
python analyze.py
```

The archived logs already contain timing, size and checksum data. Run analyze.py directly to reproduce [results](results.txt). The client records each read, starting with the first PCM sample. Each pair is matched by prompt index, not generated duration. Reported metrics average the two boot summaries, including the two per-boot nearest-rank P95s. Throughput counts generated audio seconds per wall second including drain. RTF averages each request's completion latency divided by generated duration. Relative changes are ratios of boot means.

Each raw results row lists concurrency, tag, audio seconds/s, mean end-to-end seconds, P95 seconds, mean RTF, mean duration, elapsed seconds, requests/s, mean first audio, P95 first audio, P95 required prebuffer in seconds, then simulated underrun fractions at 100/200/500 ms. Required prebuffer is the maximum over reads of elapsed time since first audio minus previously received PCM duration, floored at zero. Client reads may split or combine server chunks. The simulation does not measure audible playback or network jitter in production.

ASR scores use normalized English word edits and Chinese character edits. Paired 95% bootstrap intervals resample prompts, excluding boot variability. SciPy warned about the installed NumPy version. Neither ASR nor controlled synthetic frame comparisons establish acoustic equivalence.

## Observations

| C | Audio s/s | Mean RTF | First audio mean / P95 (ms) | Completion mean / P95 (ms) |
|---|---:|---:|---:|---:|
|1|1.674 → 1.537|0.618 → 0.658|781 / 937 → 818 / 1016|2579 / 4183 → 2753 / 4226|
|32|25.56 → 29.00|1.054 → 0.962|1354 / 1535 → 1244 / 1492|4464 / 6763 → 4047 / 6029|

C32 throughput rose in both pairs (+19.6%, +7.7%). The simulated 100 ms underrun count fell from 33/256 to 20/256. All events occurred in the first pair. P95 required prebuffer averaged 132 → 136 ms, so these data do not establish a tail improvement. The final read followed first audio by over 50 ms for all 640 requests.

C1 throughput changed by +13.5% then −24.0%, averaging −8.2%. Mean audio duration changed by −0.1%. The baseline varied considerably between service boots. The cause is unresolved. Do not extrapolate the concurrency result to single-stream latency. No paired PCM hashes matched with uncontrolled sampling.

| Load | English WER | Chinese CER |
|---|---:|---:|
| C1 | 1/350 → 6/350 | 23/588 → 33/588 |
| C32 | 14/1400 → 13/1400 | 83/2352 → 90/2352 |

C1 error counts rose in both languages. This short sample is insufficient to establish equivalence or attribute the change to the optimization. See the per-prompt records in scores.jsonl.

## Correctness (A vs final stacked B)

Run in the B checkout with the A Talker source available separately. The extra replay imports the baseline Talker and uses the installed package's mask helper for both. It controls LM inputs and codebook logits, reorders requests, cancels and reuses IDs, and exercises EOS, partial prefills and text rows. No model weights are used for this replay. The baseline and candidate execute the same codebook sampling algorithm. This is separate from the uncontrolled service test.

```sh
python compare_dispatch.py /path/to/A/vllm_omni/model_executor/models/higgs_audio_v2/higgs_audio_v2_talker.py
python -m pytest -o addopts= -q tests/model_executor/models/test_higgs_audio_v2_sampling.py tests/model_executor/models/higgs_audio_v2/test_delay_pattern_mask.py
```

All 40 steps matched on biased logits, emitted frames, recent history and CUDA RNG. Cleanup succeeded. The test environment contained the two modules, test helpers and pytest-mock. Default parallel flags disabled. 45 passed with two warnings. See compare.log and cuda.log.

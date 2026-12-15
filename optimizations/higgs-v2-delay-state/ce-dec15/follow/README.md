# Higgs v2 CUDA graph validation and sampler follow-up

Same stack, model, prompts and guarded diagnostic as [the previous screen](../), including TRITON_ATTN and the A+B Talker. One new process. E means graph enabled. X means E plus the width-aware Triton nucleus mask and direct multinomial fast path (C). The trial does not measure the gain over upstream main or over FlashAttention. Internal single-tenant measurement hooks are not suitable for deployment.

## Closed-loop C32 WAV

After 16 warm-up requests per arm, E/X/X/E, 128 requests per phase, order rotated by 32 halfway through. No seed reset under concurrency. Client throughput includes drain, P95 is averaged over per-phase nearest ranks. No first audio claim. Separate profiling and shadow phases excluded.

| Metric | E | E+C |
|---|---:|---:|
| Audio seconds/s | 50.48 | 56.34 |
| Requests/s | 11.65 | 13.33 |
| Mean RTF | 0.561 | 0.515 |
| Mean end to end (s) | 2.399 | 2.156 |
| P95 (s) | 3.510 | 3.111 |
| Mean audio duration (s) | 4.333 | 4.227 |

Throughput increased by 11.6% (+8.3% and +15.2%). A promising screen. Original no-graph trials did not reproduce a speedup, and this run does not isolate timing drift or the effect of each sampler change.

## Alignment and quality

In the earlier sweep the first two phases each had 33 Chinese edits per 1176 characters. E2 had 56 vs B3's 38. The four largest net increases came from prompt indices 3, 5, 33 and 63. Here four additional paired C1 probes (3, 33, 41 and 63, including a truncation case) produced byte-identical PCM between ordinary execution and E at equal seeds. This does not reconstruct earlier RNG states.

A diagnostic phase served 64 real prompts at C32. For each eligible E replay, compare a snapshot of its final hidden states to a second ordinary forward with the same batch and attention context, before sampling. This reuses KV storage and writes the current token twice. It is not an independent end-to-end generation. All 6,578 rows across 264 replay steps and 28 observed batch sizes matched exactly. Mixed prefill and graph-ineligible steps are excluded. See checks.txt and real.trace.

## Trace

Open higgs-perfetto.json.gz in Perfetto. It contains a separate 20-replay window under E without C, after eight replay steps, from 48 requests at C32. Machine metadata was removed. CPU annotations averaged 1.139 ms for the audio drawing routine vs 15.86 ms between entries with profiling enabled. Correlated CUDA kernel durations averaged 154 μs per draw. These overlapping timings are not additive. Host synchronization and launch overhead are visible. No comparison trace of X was taken, so the trace alone cannot attribute an 11.6% improvement to C.

Run python summarize.py, python validate.py, python quality.py and python trace_summary.py higgs-perfetto.json.gz in this folder. The first command also reads the prior scores in the parent. Phase controls, timings and checksums are in real.jsonl. instrument.py operates on a scratch copy of the prior E prototype. The model paths and setup are local to this diagnostic.

On these 512 measured outputs, E vs E+C English WER was 16/1400 → 13/1400 and Chinese CER 116/2352 → 89/2352. Both paired prompt bootstrap intervals in quality.txt span zero. Same faster-whisper scoring setup as the parent study, including SciPy's NumPy compatibility warning. No claim of improved quality. C1 probes compared B and E only.

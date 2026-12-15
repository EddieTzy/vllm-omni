# Higgs Audio v2 sampler and audio-only decode graph screening

Single RTX PRO 6000 Blackwell Server Edition 96 GB, vLLM 0.35.0, torch 2.14.0+cu132, Triton 3.8.0. Baseline B here includes routing reuse and the MRv2 device delay state (c88f411691b4cfc9c56728ad50c75675ade7c1aa). These are diagnostic experiments, not production patches. No upstream vLLM edits. No changes to codec or flow between arms. No async chunking. Default voice, non-streaming WAV. The 64 SeedTTS prompts are shared with the [earlier study](../mrv2-dec15). All C32 phases refill requests immediately and include drain. One server boot per experiment. Switch implementation only after every response completes. Do not use this global diagnostic selector on a shared service.

## C

The screen uses FlashAttention 2 and eager execution. B is unmodified sampling. P adds the all-valid direct multinomial path, preserving the fallback for invalid rows. C adds a width-aware Triton top-p mask to P. Sort and cumulative probabilities remain PyTorch operations, and the existing RNG and tie order are retained. A per-request random stream would change the original generator contract. The all-valid check still synchronizes. The diagnostic selector reads the phase during multi-token calls across all arms. File checks and request ordering can affect small timing differences.

[CUDA checks](unit.log) include 8/32/128/256 rows, ties, fully masked and invalid rows. All 48 cases per candidate matched sampled IDs and subsequent generator state. The 256-row median time per call in a synchronized loop was 436.75 μs baseline, 307.81 direct, 409.32 mask alone and 277.15 combined. These synthetic timings do not include model inference.

After 16 warmups per variant, four seeded C1 checks per arm produced identical PCM. Six 128-request C32 phases ran B/P/C/C/P/B with a 32-prompt rotation in the second half. Throughput averaged 37.63 / 33.04 / 35.86 audio seconds/s for B / P / C. C vs B changed by −1.73% and −7.50%. Earlier prototype gains did not reproduce. No recommendation to submit. This single-boot screen cannot attribute the difference to a particular operation.

## Reproduction

Run report.py C E against the archived JSONL. Columns per phase are audio seconds/s, requests/s, mean latency, nearest-rank P95 latency, mean per-request RTF and mean generated seconds. Means weight each phase equally. C1 probes compare bytes, not stable throughput. The time in the client measures HTTP including full WAV reads. No per-request seed in C32.

## E

On the same B code, use the vLLM-Omni MRv2 runner to stage request-keyed audio feedback into a persistent buffer. Capture the audio-only backbone with the existing vLLM graph manager. Guard mixed/prefill and missing-history requests. Test only plain TTS, single GPU, no speculation or async scheduling. The prototype deliberately fails on unexpected padded sizes. It does not establish safety for arbitrary generation requests or scheduler changes.

Both phases use TRITON_ATTN, graph mode FULL_DECODE_ONLY and exact capture sizes 1–32. The diagnostic selector forces ordinary execution (B) or enables graph replay for eligible single-token decode steps (E). The capture took about 3 seconds and 0.12 GiB. E.trace logs the first hit per tag and shape in the feedback staging hook immediately before replay, not total replay counts. Each C32 graph phase used 30 different sizes, and the controls never called the staging hook. No change to the underlying vLLM graph manager or length bucketing. This does not test FlashAttention 2 graph parity.

After 16 warm-ups per arm, all six C1 pairs at matching seeds returned byte-identical PCM. These probes averaged 3.496 → 1.428 seconds, RTF 0.720 → 0.287. Only six prompts. The separate 512-request sweep used B/E/E/B, 128 requests per phase with a 32-prompt offset on the second pair.

| C32 | Ordinary | Audio-only graph |
|---|---:|---:|
| Audio seconds/s | 30.58 | 53.90 |
| Requests/s | 7.23 | 12.73 |
| Mean completion s | 3.758 | 2.298 |
| P95 completion s | 5.462 | 3.404 |
| Mean RTF | 0.895 | 0.549 |
| Mean generated seconds | 4.229 | 4.235 |

Throughput +76.3% within the same Triton Attention service (+75.0%, +77.5%). The earlier C experiment B control on FlashAttention 2 was 37.63 audio seconds/s in a different boot. No paired default-backend claim. No streaming or time-to-first-audio claim. Independent restarts, dynamic mixed batches, cancellation and preemption need validation before proposing production changes.

The diagnostic E patch applies after appending hook to the B Talker. The C variants are generated using build.py on the uninstrumented B source in src. Use a scratch directory mounted as /data/ce15. Place the model at /data/higgs-v2 and codec at /data/codec. Put the selected source and diagnostic directory on PYTHONPATH, start vllm serve /data/higgs-v2 --omni --deploy-config raw.yaml --host 127.0.0.1 --port 19878 --trust-remote-code for C, or use e.yaml and the instrumented graph source for E. Write B to mode before startup. Run python client.py C or python client.py E in the diagnostic directory, redirecting stdout to C.jsonl or E.jsonl. Do not apply this hook to a live multi-client service. The analysis scripts run without model weights.

[ASR](quality.txt) on all 512 E sweep outputs: English WER 26/1400 → 16/1400, Chinese CER 71/2352 → 89/2352. Each language has 32 unique prompts per arm repeated four times. Faster-whisper, explicit language, beam 5. SciPy emitted a NumPy version compatibility warning. The paired bootstrap in evalasr.py resamples prompts only. This is a quality risk signal, not evidence of equivalence or causality. Raw service sampling was uncontrolled at C32.

# Higgs Audio v2 — MRv2 graph replay and codec sampling

## Scope

This is a **stacked experiment** on a fork. No measurement here isolates a patch against upstream main. The objective is to serve concurrent TTS requests faster. The decoder repeatedly dispatches the same audio-only backbone. Separately, the sampler builds and scatters a top-p mask and compacts valid rows on every draw.

- Start from routing reuse A (#12335, `4e0bd6a45c60fcab31c625fc99633266baf0c80a`). Apply B.patch for MRv2 delay state (`c88f41169`). All servers also use the same streaming alignment processor from #12340 at `36eb81d710c19c5f2f34e4dfc6f97a2408e1fa6b`, SHA256 `36bcea4daaf20a8f26c74c4421af43de24c1a2b7ec24387a23b1c1ef52938ff0`. The processor is a test dependency only.
- **B** runs the talker eagerly using TRITON_ATTN.
- **E** adds E.patch (`00d05652c`) and graph.yaml. MRv2 checks the scheduled rows for live histories, prefill and the actual previous token. This includes a host synchronization. It batches the feedback embeddings by request and writes them into a persistent buffer. Only the uniform audio backbone replays. Both batched embedding and replay contribute to this comparison. No change to vLLM core. The default deploy config remains eager.
- **X** adds C.patch (`57c933699`) to E. Keep the original top-k, descending sort, cumulative probability and multinomial. Fuse the shifted threshold and scatter into a single Triton kernel. Skip boolean compaction when all rows are valid. Keep invalid-row fallback and the all-valid synchronization. Numbers refer to the combination of both sampler changes.
- Apply compatibility.patch to E or X for the final dispatch guard and documentation (`8be30737d` / `adbf72ee7`). This extra condition preserves piecewise dispatch on models excluded from FULL capture. It is true on the FULL-capable E and X configs. The six timed services used the earlier revisions. Diagnostics used the guard at 251efa8a0. Two LoRA tests with an uninitialized runner then exposed a missing attribute. The final guard requires initialized FULL support and otherwise skips the hook. This does not change the exercised serving path.

## Reproduce

Use separate clean checkouts. Apply the patches above with git apply. For each checkout, copy the indicated processor from the alignment commit into vllm_omni/model_executor/stage_input_processors/higgs_audio_v2.py. Point the YAML audio_tokenizer_id fields to your codec and change /data/higgs-v2 in the client if needed.

Single RTX PRO 6000 Blackwell Server Edition 96 GB, vLLM 0.35.0, torch 2.14.0+cu132. Talker d80c511612b3040ff2877ce3d408747df1739f11, codec 815a03f1b57dcb5ae918db415f22cd0c8a6f0f54. TP1, synchronous scheduling, both stages on one card. Graph sizes 1 through 32. No other service traffic.

```bash
# In the appropriate checkout with that source on PYTHONPATH
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 OMP_NUM_THREADS=4 vllm serve /data/higgs-v2 --omni --deploy-config /path/to/graph.yaml --host 127.0.0.1 --port 19874 --trust-remote-code
# In a fresh directory containing bench.py and rt_corpus.json
python bench.py E > E.jsonl
```

Restart between tags B, E, X, X2, E2, B2. Use eager.yaml for B and B2. All tags use async_chunk=true. PCM streams directly, WAV returns the entire utterance from the same incremental server. Do not compare WAV directly with the earlier async_chunk=false trial. Each boot warms up with 16 requests of each type and measures 128 at C32 then 32 at C1 per format. The client continuously replaces completed requests, with a finite drain. SeedTTS default voice, 32 English and 32 Chinese prompts. Second boots rotate the prompt order by 32. No per-request seed in the measured run.

Run python analyze.py against the archived JSONL. Metrics are equally weighted means of the two boot summaries, including the two nearest-rank P95s. Throughput is generated audio seconds per wall second, RTF is the mean of elapsed time divided by audio duration per request. First audio measures two PCM bytes. gap95_ms is P95 of the maximum simulated playout deficit after first audio. stall100_pct counts requests that exceed 100 ms of prebuffer. HTTP reads may coalesce chunks. These simulations do not guarantee smooth playback.

Use python score.py > scores.jsonl with the saved local PCM outputs and faster-whisper in /data/asr, SciPy, NumPy, OpenCC and jiwer. Only edit counts and hashes are needed for the archived analysis. The paired bootstrap resamples prompt IDs and excludes boot variability. ASR cannot establish perceptual equivalence.

## Timed results

1,920 measured requests across six fresh servers. See [results.txt](results.txt) for every boot rate, P95s, durations, request rates, deficits and changes. Throughput in generated audio seconds/s. Times below in ms.

| Client | Concurrency | Variant | Throughput | Mean RTF | First | Mean total | P95 total |
|---|---:|---|---:|---:|---:|---:|---:|
| PCM | 32 | B | 26.48 | 1.050 | 1353 | 4386 | 6313 |
| PCM | 32 | E | 42.53 | 0.682 | 940 | 2858 | 4259 |
| PCM | 32 | X | 47.75 | 0.612 | 863 | 2603 | 3957 |
| WAV | 32 | B | 25.41 | 1.023 | — | 4373 | 6443 |
| WAV | 32 | E | 45.66 | 0.650 | — | 2753 | 4100 |
| WAV | 32 | X | 52.21 | 0.549 | — | 2314 | 3379 |
| PCM | 1 | B | 1.39 | 0.732 | 913 | 2968 | 4293 |
| PCM | 1 | E | 3.54 | 0.284 | 374 | 1159 | 1691 |
| PCM | 1 | X | 3.76 | 0.270 | 355 | 1148 | 1631 |
| WAV | 1 | B | 1.36 | 0.744 | — | 3046 | 4738 |
| WAV | 1 | E | 3.50 | 0.288 | — | 1232 | 1785 |
| WAV | 1 | X | 3.50 | 0.288 | — | 1227 | 1833 |

At C32 E increases streaming throughput by 60.6% over B. Adding C increases it another 12.3% over E (paired changes +9.5% and +14.9%). With the same incremental server returning whole WAVs, C adds 14.4% (+8.1% and +20.5%). The two eager WAV rates vary widely (21.57 and 29.26). Use the two-boot values as observations on one system. At C1 the sampler's throughput direction changes between pairs. Streaming X generates 5% longer audio on average than E, while requests/s hardly changes. No claim of stable C1 sampler speedup. The earlier eager FA2 sampler screen was negative. This comparison cannot establish an unconditional sampler benefit on other backends.

## Separate diagnostic boots

Two additional services, Eprof and Xprof, use the same graph config and processor. After warmup, each of eight single-request prompts resets the CUDA generator on prefill to 2345 plus the prompt ID. All eight WAV payloads (decoded PCM) match by SHA256, see pcm.txt. The timed sweep has no such reset. A separate C32 burst of 48 requests records 20 graph replays starting after eight replays. Open E-perfetto.json.gz and X-perfetto.json.gz in Perfetto. The sanitized traces omit machine metadata and tensor inputs.

| Per draw | E | X |
|---|---:|---:|
| Mean CPU annotation (ms) | 0.946 | 0.733 |
| Correlated GPU kernel calls | 44 | 27 |
| Summed correlated kernel time (µs) | 160.26 | 128.37 |
| Summed GPU graph kernel time per replay (µs) | 6033.37 | 6032.74 |

The sampler issues fewer kernels and spends less time inside the host annotation. Draw intervals under profiling actually increased from 14.81 to 15.22 ms. The two bursts are not lockstep, and host and device work can overlap. The trace supports the mechanism without attributing the entire service improvement to these kernels. Run python trace_summary.py E-perfetto.json.gz or use X instead of E. Run python profile_check.py for the controlled checks.

To reproduce diagnostic instrumentation in a disposable parent directory with Esrc and Xsrc containing the timed sources, save the worker from 251efa8a0 as final_runner.py (same serving behavior as the final compatibility patch). Run python instrument.py E and python instrument.py X to create Eprofsrc and Xprofsrc. Adapt /data/ceprod15 to the shared diagnostic directory. Start each instrumented service separately and run python probe.py Eprof or python probe.py Xprof, redirecting stdout to the matching .jsonl file. Do not instrument production services.

## Correctness and limits

All 1,920 measured payloads were transcribed. The local SciPy build warned about NumPy 2.5.5 being outside its supported range. The client verified PCM lengths, and the scorer verified payload hashes. C32 streaming English WER was 7/1400, 15/1400 and 13/1400 (B/E/X). Chinese CER was 79/2352, 89/2352 and 92/2352. C32 WAV English WER was 43/1400, 10/1400 and 16/1400. Chinese CER was 95/2352, 82/2352 and 87/2352. Both pairwise C32 prompt bootstrap intervals include zero in every cell. X has higher observed Chinese CER than E in all four load/format cells. Do not claim quality parity. Seeded checks and the earlier same-step replay diagnostics are separate evidence. Generation lengths, scheduling and random draws vary across independent servers.

Final regression on the combined candidate: 216 passed with 92 warnings. The GPU image uses pytest-mock and the repository pyproject but excludes the broader conftest environment. The checks used the original stage processor, without the alignment overlay, and no probe instrumentation. Pre-commit checks ran over the changed files. See checks.txt and hooks.txt.

```bash
python -m pytest -q -o addopts= --noconftest tests/worker_v2/test_omni_gpu_model_runner.py tests/model_executor/models/test_higgs_audio_v2_sampling.py tests/model_executor/models/higgs_audio_v2/test_{nucleus,delay_pattern_mask}.py --tb=short
```

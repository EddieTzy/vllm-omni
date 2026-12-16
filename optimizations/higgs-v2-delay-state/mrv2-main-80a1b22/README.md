# Higgs Audio v2 MRv2 delay state

Standalone HTTP WAV A/B, with no routing, CUDA graph, streaming alignment or top-p fusion patch. The labels A and B in this directory mean upstream main and this PR, respectively. They do not denote the earlier routing comparison.

| Arm | Source | Configuration |
|---|---|---|
| A, A2 | 697f16cd3f7ab0a58920b0d353ed70b6c4d03cf7 | raw.yaml |
| B, B2 | 80a1b229af9c516cb9b861abc238a0a1035baba2 | raw.yaml |

## Reproduce

One NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB (driver 580.196.07), torch 2.14.0+cu132, vLLM 0.35.0, Transformers 5.22.0, Triton 3.8.0. Single GPU, two stages, MRv2, eager BF16 Talker, FlashAttention 2. Both arms use identical YAML with max_num_seqs 32, no prefix caching, no async scheduling and async_chunk false. GPU memory utilization 0.60/0.25. Stage 0 temperature 1, top-k 50, top-p 0.95, deployment seed 42. The client does not set a per-request seed. No reference audio.

Use the following Hugging Face snapshots, or update the local paths in the YAML, client and scorer.

| Directory | Repository | Revision |
|---|---|---|
| /data/higgs-v2 | bosonai/higgs-audio-v2-generation-3B-base | d80c511612b3040ff2877ce3d408747df1739f11 |
| /data/codec | bosonai/higgs-audio-v2-tokenizer | 815a03f1b57dcb5ae918db415f22cd0c8a6f0f54 |
| /data/asr | mobiuslabsgmbh/faster-whisper-large-v3-turbo | 0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf |

Run from a fresh working directory. Use each checkout on PYTHONPATH and restart the service before each arm in order A, B, B2, A2.

```bash
export PYTHONPATH="$PWD"
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 vllm serve /data/higgs-v2 --omni --deploy-config /data/solo5adc/raw.yaml --host 0.0.0.0 --port 19874 --trust-remote-code
# Client on the same host from the evidence directory. Change the label after each restart.
arm=A
python3 -u bench.py "$arm" > "$arm.jsonl"
# After all four arms, with faster-whisper, OpenCC, SciPy, NumPy and jiwer installed
python -u score.py | python extract.py > scores.jsonl
python analyze.py
```

Each boot uses 16 warmup requests at C16 followed by 128 requests at C32 and 32 at C1. Each phase drains before the next starts. Clients immediately replace completed requests. The same 64 SeedTTS target texts alternate English and Chinese. The second pair starts at index 32. Each C32 phase goes through the entire corpus twice. No waveform-length constraint. Durations and batch composition vary. Throughput counts generated seconds per wall second including drain. RTF is the mean of per-request latency divided by generated duration. Results average two independent boot summaries per arm, including per-boot nearest-rank P95s. No streaming claim.

## Artifacts

Generated speech only. Each measured request is archived as lossless 24 kHz mono FLAC under generated/ARM/wavCONCURRENCY-ROW.flac. Match the zero-based row in ARM.jsonl, then look up texts[i] in rt_corpus.json for the exact input. The SHA256 is for the decoded signed 16-bit little-endian PCM. Run python artifact.py A with FFmpeg to decode and verify against the original response hashes, repeating for the other arms. The client saves the PCM before transcoding. No warmup audio is published.

OmniTiming lines are in completion order per arm. The first 16 are warmup. Since phases never overlap, the next 128 are C32, then 32 C1. Run python stages.py for phase medians and maxima. Stage durations come from the server's rounded fields. A reported zero transfer does not establish zero scheduling cost. The server does not expose separate response encoding and postprocessing times here. Client and server timings have different scopes. The .mem files contain one nvidia-smi memory.used sample per second taken during client execution including warmup, excluding server startup. These are whole-card observations, not allocator peaks.

ASR uses faster-whisper on CUDA FP16 with beam size five, resampling 24 kHz to 16 kHz. See score.py for language-specific normalization. The paired bootstrap resamples prompt IDs, excluding launch variance. Transcription errors do not measure speaker similarity or perceptual quality.

## Findings

At C32, mean audio seconds/s rose from 22.18 to 25.71 (+15.9%). Mean completion fell from 5.487 to 4.701 s. Generated duration was 4.2% shorter, so the latency change includes a workload difference. At C1, throughput rose from 1.33 to 1.41 (+5.9%) and P95 moved by 2 ms across means of two boot summaries. The runs used independent sampling. No quality improvement is inferred from the ASR counts. The scoring environment reported a SciPy warning about NumPy 2.5.5 being outside its supported range.

See results.txt (boot rows are concurrency, arm, audio s/s, mean completion s, P95 s, mean RTF, mean generated s, wall s, requests/s), stages.txt, test.txt, hooks.txt, and head.sha256. All 640 measured files were decoded and checked against the PCM hashes. Example pairs for the first two texts at C32 are [base English](generated/A/wav32-0.flac), [candidate English](generated/B/wav32-0.flac), [base Chinese](generated/A/wav32-1.flac) and [candidate Chinese](generated/B/wav32-1.flac).

To run the controlled 40-step CUDA dispatcher comparison, set PYTHONPATH to the PR checkout and run the following with the upstream source tree at /data/Asrc. The harness uses synthetic hidden states and a stub audio head, exercises the actual mask, bias, sampling and delay update, reorders requests and reuses an ID. It checks exact biased logits, published code rows, the last seven history frames and CUDA generator state. It does not compare synthesized waveforms.

```bash
python compare_dispatch.py /data/Asrc/vllm_omni/model_executor/models/higgs_audio_v2/higgs_audio_v2_talker.py
```

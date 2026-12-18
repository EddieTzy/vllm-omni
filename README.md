# Qwen2.5-Omni-7B generated audio and validation

The WAVs are AI-generated speech from Qwen2.5-Omni-7B, mono PCM16 at 24 kHz. Numbers identify WildSpeech-Bench rows in plan.json. See bf16_test/requests.json for the actual generated answers and metrics.csv for codec, Mel and raw float32 waveform hashes. Do not treat generated responses as verified information. The first three evaluation rows are included (632, 349 and 304). The original natural inputs are available through tencent/WildSpeech-Bench at the pinned revision. No input recordings or model weights are included.

## Candidate Code2Wav replay

One RTX PRO 6000 Blackwell 96 GB, PyTorch 2.14.0+cu132 and vLLM 0.35.0. Base ef0119f622126aac2e1a7a8f78ae9c6d2983f36c and head 20e6446eaff628d01c40b39c4cd3197ab9a67eaa. Results are paired correctness checks. The elapsed seconds in results.log include cold calls on a shared GPU. Do not use them to estimate speedup.

The head ran with the option off and on. Each off hash matches base, and each on hash matches the older PyTorch BF16 run for the same code and seed. The hashes cover float32 before WAV conversion. The cache counter reports bytes. All three arms use the same preloaded Token2Wav checkpoint state and captured inputs. The replay substitutes an ordinary dense linear for the unsharded QKV and injects the constructed model instead of initializing the full registry. It exercises the actual wrapper, cache population, DiT and vocoder, without engine scheduling or a fresh HF checkpoint load.

To repeat, check out the head, place these scripts outside the package, and use the following with the checkout on PYTHONPATH. The local /out assets are required. capture.py documents the diagnostic capture of state.pt, config.json and per-row (args, kwargs) from the model forward during the original English speech workload. /tmp/mode holds the dataset row ID and seed. Use only a local trusted checkpoint and the model's default voice. Mount the output directory as /evidence.

```bash
git show ef0119f622126aac2e1a7a8f78ae9c6d2983f36c:vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni_token2wav.py > baseline.py
python -u replay.py
```

## Prototype evidence

The two bf16 directories contain the earlier per-request data and diagnostic scripts, not the submitted path. Revision d12bddafc2ba560aa2ff522da280e68d25f7d553 with prototype hooks. The scripts depend on the experimental dispatcher and local model assets. Single process, C1, non-streaming, one warmup per arm, six orders each used three times, 18 different questions. Greedy Thinker, Talker temperature 0.9, top-p 0.8, top-k 40, 2048-token cap, paired per-row seeds. Timed from generate through CPU waveform including diagnostic synchronization. Whisper large-v3-turbo English beam 5 against Thinker text and CAMPPlus against FP32 audio. No listening test. The aggregate numbers are exploratory and do not establish performance of the submitted commit.

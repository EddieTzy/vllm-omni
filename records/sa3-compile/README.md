# Stable Audio 3 regional compilation

The comparison uses upstream vllm-project/vllm-omni at `32a3cc307fe520041e32398bae64489ba2740525` (base) and EddieTzy/vllm-omni at `1e48079f7c8c835d69ec436e32258619b73c3416` (native). Both include #11544. Neither includes #11679. The only runtime differences are the two model source files in that diff.

One NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB, driver 580.196.07, PyTorch 2.14.0+cu132, vLLM 0.35.0, Triton 3.8.0, Transformers 5.22.0. The snapshot is stabilityai/stable-audio-3-medium-base at c397d9a6912dc8b1f71a80e7b9673f4d307e7f8c. The runtime uses a BF16 DiT and FP32 audio decoder. The two fixed prompts describe jazz and ocean waves. See final_serve.py for the exact payloads.

## Reproduction

Run prepare.py with huggingface_hub in a fresh environment with a writable /study/model. Use that directory as a read-only mount for the experiment. In a disposable GPU container with matching dependencies, use an empty working directory and a writable /out directory. Set BASE and HEAD_SHA to the two revisions above, REPO to an absolute checkout with both commits, and RECORD to this record directory. The script replaces two source files only in the disposable tree.

```bash
git -C "$REPO" archive "$BASE" vllm_omni pyproject.toml | tar xf -
mkdir candidate
for f in pipeline_stable_audio_3.py stable_audio_3_transformer.py; do
  git -C "$REPO" show "$HEAD_SHA:vllm_omni/diffusion/models/stable_audio_3/$f" > "candidate/$f"
done
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4
python -u "$RECORD/final_serve.py" >run.log 2>&1
```

## Measurement

Four fresh server processes in ABBA order share a compiler cache. Each receives two excluded warmups (6 s and 30 s with 8 steps) and six timed HTTP calls. Seeds 42 and 43 are matched between the first two boots, 44 and 45 between the last two. Requests use guidance 7 and run serially. Timing ends after receipt of the complete WAV, before saving it. Latency includes server scheduling, generation and response encoding. Stage times and cache stalls are not isolated. The sample cannot establish cold-start, concurrency or cross-device behavior.

Run `python verify.py` here to validate all measured files against results.json and regenerate the table. RTF is wall time divided by output duration. Max is the slowest of four measurements per arm per row. Outputs are stereo at 44,100 Hz, with 264,600 or 1,323,000 frames. The raw rows include warmup timings and hashes. Only timed files are retained. The compile log contains selected server lines. Matching hashes cover these requests only.

An unrelated service was resident while the first baseline process started. Its health endpoint showed zero pending requests at five-second sampling intervals until the service exited around the start of timed collection. These are small-sample observations. The two paired boot reductions are reported separately in the PR to expose variation.

| Output / steps | Main mean → PR (ms) | Reduction | Mean RTF | P50 ms | Max ms | WAV + PCM matches |
|---|---:|---:|---:|---:|---:|---:|
| 6s / 8 | 364.4 → 261.3 | 28.3% | 0.0607 → 0.0436 | 357.4 → 259.6 | 395.8 → 277.9 | 4/4 |
| 6s / 50 | 1999.7 → 1381.5 | 30.9% | 0.3333 → 0.2303 | 2007.4 → 1393.6 | 2116.6 → 1413.1 | 4/4 |
| 30s / 100 | 3967.9 → 2567.4 | 35.3% | 0.1323 → 0.0856 | 3925.0 → 2591.5 | 4146.2 → 2602.5 | 4/4 |

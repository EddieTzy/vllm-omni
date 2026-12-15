# CosyVoice3 estimator attention study

The fixed-count study used vLLM-Omni 937701818f20921be2e8cae7039d42709aaaaf28, vLLM 0.35.0, one RTX PRO 6000 Blackwell Server Edition, CUDA 13.2, torch 2.14.0+cu132 and TensorRT 10.16.1.11. See [environment](environment.json) for plan hashes. Each arm used a separate service boot with a prebuilt fixed CFG batch 2 estimator. Only the plan varied. The production option was added later. The dynamic profile has CPU graph coverage only.

|Arm|C1 audio s/s|C8 audio s/s|C8 mean RTF|Mean first / end (ms)|C8 simulated stalls|Device peak GiB|
|---|---:|---:|---:|---:|---:|---:|
|base|10.54|18.91|0.4314|962 / 2456|5/128|47.17|
|bf|10.88|22.70|0.3594|774 / 2038|0/128|44.98|
|native (experimental plugin)|10.81|21.75|0.3751|810 / 2128|0/128|44.95|

[All fixed-count results](fixed/performance.csv) include P95. GPU memory was sampled about once a second across the boot including warm-up. Throughput divides generated seconds by wall time including drain. RTF averages each request's wall time divided by audio duration. First measures time to the first nonempty client read. The stall proxy asks if playback starting 100 ms after first bytes would exhaust received PCM at any later read. Network reads may combine chunks. This is a simulation on localhost.

## Audit and reproduce

Run `python verify.py` here to check PCM hashes, chunk sizes and corpus IDs. [Audio](audio) contains 24 kHz mono signed little-endian int16 PCM archives and example WAVs. Each request log records read times and sizes. Run `cd fixed && python report.py && python timings.py` in a scratch copy. [OmniTiming summaries](fixed/timings.txt) give median and maximum in seconds except transfer_ms. Intervals overlap. Compare distributions within phases, as completion order may differ. [Sustained](sustained) has a separate 120 s ABBA run and summarize.py. C8 and C16 improved about 20% there. Earlier [instrumented runs](historical) include a C1 regression. Small-batch results varied across boots.

To exercise the production change with the same workload, start a fresh service for each setting, changing true to false for the baseline. Use the supplied autocast FP16 estimator export and separate clean engine caches. Confirm the selected engine in logs.

```bash
vllm serve FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --omni --host 127.0.0.1 --port 8091 --trust-remote-code --stage-overrides '{"0":{"attention_backend":"TRITON_ATTN","enforce_eager":false},"1":{"hf_overrides":{"cosyvoice3_trt_bf16_attention":true}}}'
# Another terminal, from this directory
python fixed/get_refs.py
python fixed/client.py --tag fresh-bf
```

Use fresh tags because logs append. SeedTTS evaluation uses 32 English and 32 Chinese prompts with the original references and text. The downloader checks SHA-256. The client warms all 64, settles each phase, then continuously replaces completed requests at C1 (64) and C8 (128). These are repeated prompts. For sustained traffic copy refs into sustained/ and use its client. The plugin arm is archival only.

To rescore, unpack each archive into fixed/ARM/ and fetch refs. Run `python fixed/quality.py MODEL_DIR` with openai/whisper-small in MODEL_DIR/asr-model and the model's campplus.onnx in MODEL_DIR. Requires the serving Python environment plus OpenCC, transformers, scipy, soundfile and ONNX Runtime. [Scores](fixed/quality.log) use greedy language-specific transcription, normalized character edit distance (including English), and CAMPPlus cosine to the reference. Differences are descriptive. This does not establish identical audio or perceptual equivalence.

## Graph evidence

[Profiles](profiles) include TensorRT inspector layers (13 vs 22 fused attention layers), QK ranges, replay logs and the separate plugin error samples. Peak absolute score 3,039,419 exceeds the FP16 limit. All 36 FP16 replays had nonfinite output. BF16 stayed finite. With the PR installed, run these CPU checks on the export identified in [validation](profiles/validation.txt).

```bash
python profiles/reference.py flow.decoder.estimator.autocast_fp16.onnx measured.onnx
python profiles/compare_export.py flow.decoder.estimator.autocast_fp16.onnx measured.onnx
```

reference.py reconstructs the study-specific graph by block name. The production matcher discovers the pattern structurally and keeps updated value metadata. The checks compare nodes and initializers, not engine tactics or numerical output.

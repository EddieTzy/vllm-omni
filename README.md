# Qwen2.5-Omni Talker reply placement

Exploratory diagnostics on b839226cdc4ac480124551552978cebe446741f1. Single RTX PRO 6000 Blackwell 96 GB, vLLM 0.35.0, PyTorch 2.14.0+cu132. Non-streaming AsyncOmni on Qwen2.5-Omni-7B, shared GPU for Thinker, Talker and Code2Wav, MRv2, concurrency limits 8/8/1. No DiT precision changes. Client C8 with completion-based refill and drain. Two groups of 16 different WildSpeech-Bench questions selected in the order of an existing random draw, with identical input IDs and seeds within each comparison. Thinker greedy, Talker temperature 0.9, top-p 0.8, top-k 40, repetition penalty 1.05, 4096 codec cap. No sorting by length.

Independent profiling run with 20 questions. The 48-step window had seven active rows every step, 336 pageable H2D copies of 7168 bytes and 336 cudaStreamSynchronize calls. Sum of CPU sync durations 104.13 ms includes work in flight. Summed H2D device time only 0.19 ms. Also observed 48 embeddings of seven IDs and 336 redundant single-ID embeddings with the same 8448 by 3584 table. Trace timing is not used for service gains.

Separate unprofiled service experiment with A and B warmed once each. A retains the CPU copy in thinker_to_talker_process. B keeps the detached reply queue on device via the existing GPU-resident key mechanism. The diagnostic switches branches at prefill only after the previous group drained. First-decode device was logged to check routing. The runner still performs per-row embedding lookups. Timings include diagnostics and shared-GPU interference. Wall time from client group start through final completion includes input preparation and disk writes. Per-request latency excludes file writing. RTF is the mean of individual latency divided by generated duration. Text completion is not first audio. Per-stage times include queueing. Output lengths can change because batch membership affects generation. These are descriptive comparisons, not a causal estimate from fixed codes.

## Stock Code2Wav

A 7.205 vs B 6.742 audio s/s, mean latency 36.49 vs 41.29 s. Both groups regressed. Mean Talker time decreased from 25.55 to 16.13 s while mean Code2Wav stage time increased from 6.87 to 20.49 s. Using second-resolution log timestamps for completion and start of synthesis and assuming FIFO, estimated mean pre-execution time rose from 2.71 to 15.40 s. This is an estimate that includes handoff time. GPU execution and delivery after that log line took roughly 4.16 vs 5.09 s. See queue.txt.

216 isolated decode comparisons matched exactly (random embedding tables, BF16/FP16/FP32, including offsets past the text and multi-token spans). In end-to-end runs only 19/32 generated texts matched. No paired PCM equality. Whisper large-v3-turbo English beam 5 against each request's own Thinker text scored 96/3499 vs 107/3499 word errors. No empty transcriptions or clipping. The ASR difference does not establish equivalence or a causal regression. The changed code runs after the Thinker.

Mean RTF was 0.9147 vs 1.0597. Group order was A0 B1 B2 A3, with the same inputs for A0/B1 and B2/A3.

## Second service with BF16 projections

Both arms in combo/ enable the production projection patch from vllm-project/vllm-omni#12542 at 20e6446eaff628d01c40b39c4cd3197ab9a67eaa applied to the same base. The weight cache reported 369098752 bytes. Only Talker reply placement varies within this service. A vs B throughput was 9.868 vs 10.126 audio s/s (+2.6%), mean RTF 0.6880 vs 0.6817, mean latency 27.18 vs 26.43 s. The two pairs improved 3.9% and 1.6%. Mean Talker stage time fell from 20.52 to 15.93 s while Code2Wav stage time rose from 2.45 to 5.83 s. Estimated pre-execution wait rose from 0.14 to 2.86 s. Only 18/32 texts matched and no PCM hashes matched. ASR errors were 81/3509 vs 91/3487 words without empty transcripts or clipping. Comparing A across services is exploratory because precision was changed between separate launches without counterbalancing.

These trials do not support changing the default placement. Check the final stage queue under realistic loads before interpreting any local Talker gain. This experiment did not measure streaming or first audio latency.

## Replay

Use a disposable container with the above source under /tmp/vllm_omni, the model under /data/model, a writable /result directory and the scripts under /tmp. Cache required auxiliary models. Run fetch.py with network access and compare hashes with inputs.json. For the second service start from a fresh checkout with the projection patch and use combo/multi.yaml. Run from /tmp.

```bash
export PYTHONPATH=/tmp VLLM_WORKER_MULTIPROC_METHOD=spawn
cp multi.yaml single.yaml
python install.py
cat timing.py >> vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni_talker.py
python -u ab.py multi >ab.log 2>&1
python report.py
python queue.py
```

The diagnostic installer edits the disposable source. Use the CSV files for per-request measurements and the reports for group wall times. Raw speech and generated answers are excluded.

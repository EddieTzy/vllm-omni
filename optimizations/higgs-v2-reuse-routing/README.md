# Higgs Audio v2 routing benchmark

A is 9a6e95f1633b39bacfd3268ec3b145e6b40b3212. B is 33f6467cf1495dfcd369e2c5d5254fde4bc5f578. The follow-up 4e0bd6a45c60fcab31c625fc99633266baf0c80a only removes four comments. The model is Higgs Audio v2 3B with its default voice on one RTX PRO 6000 Blackwell Server Edition with vLLM 0.35.0. See raw.yaml for both stages. No per-request seed was set.

Run the service once per arm with the matching source on PYTHONPATH. Use the local model and codec paths in the command and configuration.

```bash
VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 OMP_NUM_THREADS=4 vllm serve /data/higgs-v2 --omni --deploy-config /data/raw.yaml --port 18874 --trust-remote-code
```

Run python rt_load.py ARM > ARM.jsonl with rtA, rtB, rtB2 and rtA2 in order. Exclude c=0 warmups. Each row records the prompt index i in rt_corpus.json, elapsed time t in seconds, audio duration d and the SHA-256 digest of the decoded audio. The throughput rate is sum(d) / wall. Average t/d for RTF. Average per-boot summaries within each arm. The PCM logs include only first sample and completion timings. They cannot establish continuity or incremental codec performance.

[samples.tsv](samples.tsv) maps each playable output to its exact zero-based prompt index and PCM digest. The examples are requests 0 and 1 in submission order for every measured WAV concurrency and boot, plus the first two measured serial diagnostic responses per boot. The original 24 kHz mono 16-bit PCM was wrapped in WAV and verified against the client hashes. These are representative samples, not a concurrent WER evaluation.

c1diag files cover the separate serial comparison. c1isolate contains same-process diagnostics with RNG reset. The first two pairs in pairs.jsonl are warmups. Forward start intervals include intervening work.

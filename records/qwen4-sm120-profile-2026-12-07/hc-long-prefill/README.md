# Qwen4-35B-A3B-FP8 HyperConnection up projection and gate mix on SM120

The existing Triton kernel computes the up projection and immediately applies the four-stream sigmoid mix, avoiding a temporary BF16 gate tensor of 16 KiB per token. Main dispatch a3e7c0ea8db0 uses a separate small-M kernel on SM12x up to 32 rows. The SM90/SM80 Triton path is present upstream. The experiment tests the TP1 hidden=2048, rank=256 projection on a single RTX PRO 6000 Blackwell Server Edition. Prototype threshold: 512 scheduled tokens.

bench.py uses synthetic BF16 weights and activations, four independent banks, CUDA graphs, warmup and repeated ABBA timing. The existing Triton chain was faster than linear plus gate_mix at every sampled M >=512, ranging from 1.14x to 1.78x. The checked first bank at each of nine sizes matched exactly. This is operator-level timing. The Perfetto trace at M=3072 shows three baseline GEMMs and three gate-mix launches, and three candidate fused launches.

The test image is vllm/vllm-openai:qwen4, f247de72b. The serving comparison changes only the dispatch in candidate.patch. For this experiment the ASTs for hc_gate_mix, hc_up_gate_mix_triton, and its Triton kernel match the checked main snapshot. Other changes between the older image and main may affect whole-model results.

Related upstream work: [SM12x small-M dispatch](https://github.com/vllm-project/vllm/pull/71783), [SM100 long-prefill fusion](https://github.com/vllm-project/vllm/pull/64898).

### HTTP serving experiment

Four independent service starts in ABBA order, streaming completions, prefix caching off, temperature 0, random prompt IDs with input lengths 1536..3584 and output lengths 4..12. Clients replenish on completion at C1/C4/C16. Each start warms each concurrency before measuring 32/32/48 requests respectively. The prompts and requested output lengths at each concurrency are identical across arms. Compare the means of the two independent starts per arm. See table.txt for absolute and paired results.

| concurrency | input/output throughput change | mean TTFT change | P95 TTFT change | mean request latency change |
|---|---:|---:|---:|---:|
| 1 | -0.31% | +0.55% | +6.77% | +0.30% |
| 4 | +3.91% | -6.08% | -3.65% | -3.81% |
| 16 | +4.22% | -3.73% | -5.52% | -3.94% |

Both C4 and C16 throughput pairs improve. C16 ranges from +2.77% to +5.70%. C1 P95 increases in both pairs (32 requests per start). The fixed 12-question smoke returned the expected country on both arms for all 12; all six short answers and three of six long completions matched verbatim. Random-ID completions differed across arms and across independent baseline starts. Neither exact-output equivalence nor general quality parity is established.

To reproduce with the benchmark image, extract its nvidia/hyperconnection.py, apply candidate.patch to that file and save it as candidate.py next to run.sh; set model and cache mounts for the target host. The measured client is client.py. quality.py was executed after the timed workload on b2 and a2. Table generation: python table.py a1.jsonl b1.jsonl b2.jsonl a2.jsonl. The operator trace is separate from the unprofiled HTTP measurements. A main-based serving validation and broader quality evaluation would be needed to substantiate an upstream submission.

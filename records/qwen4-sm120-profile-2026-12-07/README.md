# Qwen4-35B-A3B-FP8 on RTX PRO 6000 Blackwell

vLLM text generation on one 96 GB GPU, driver 580.173.02. Image vllm/vllm-openai:qwen4 digest sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286, runtime 0.1.dev26393+gf247de72b. Official Qwen/Qwen4-35B-A3B-FP8 weights. Built-in LLM.generate, greedy, fixed random token IDs, no MTP or prefix caching. C indicates simultaneously submitted requests. Cases warm once before three unprofiled measurements. Medians include offline engine and client overhead. Decode jobs start with a 64-token prompt. No HTTP, streaming, quality, or production workload measurements.

| Batch | Input → output per row | Median batch time | Aggregate rate |
|---|---|---:|---:|
| 1 | 2048 → 1 | 103.6 ms | 19.8k input tok/s |
| 8 | 2048 → 1 | 529.0 ms | 31.0k input tok/s |
| 1 | 64 → 64 | 521.1 ms | 122.8 output tok/s |
| 8 | 64 → 64 | 924.4 ms | 553.9 output tok/s |

Separate profiler runs use at most 8 output tokens. For pure decode, decode_windows.py selects kernels inside GPU annotation intervals with zero context tokens and the exact generation batch. This excludes mixed steps and partially occupied tails. GPU time shares use summed kernel durations, including overlap between streams. They do not predict end-to-end gains.

- Full-width C8 decode: the two FP8 DeepGEMM expert projection shapes contribute 24.46% + 11.03%, each called 240 times in six steps. C1 counterparts contribute 8.71% + 5.70%.
- Prefill: QSA sparse paged GQA split-K contributes 14.3% at C1 and 17.2% at C8. C8 hyperconnection combine/norm and gate/mix add to 14.7%.
- First candidate for a controlled A/B is the routed-expert grouped GEMM dispatch/tile at small decode batch on SM120. Compare to the existing dispatch using identical real routed shapes, then verify full-model throughput and output agreement. This baseline does not establish a speedup.

Download the traces/*.pt.trace.json.gz files to open in Perfetto. Run kernels.py and decode_windows.py alongside measurements.jsonl and traces/ to reproduce the rankings. profile_model.py and run.sh are the collection scripts.

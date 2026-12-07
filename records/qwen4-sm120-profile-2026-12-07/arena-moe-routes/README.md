# Per-layer Qwen4 routed expert diagnostics on SM120

Single RTX PRO 6000 Blackwell Server Edition, TP1, official Qwen4-35B-A3B-FP8, main wheel 6c22c50e2. Same unfiltered Arena first-turn prompt manifest and closed-loop client as ../arena-main. The capture is a diagnostic run. For serving throughput see the separately timed baseline in the sibling record.

Captured 24 distinct physical pure decode steps of 16 active tokens. GPU buffers copy the actual top-8 expert IDs for every layer, not logical per-request positions aligned after the fact. Four CUDA events on the projection stream time each of the two GEMM calls. The worker synchronizes after the forward for the selected steps, resolves weights to layer indices by parameter address, and writes IDs, event durations, alignment and capacity. Diagnostic overhead is not a serving benchmark.

Across 960 observations the active expert count ranges from 12 to 98, median 74, with 128 valid assignments each. The observed alignment is 128. The implementation reserves 16,384 rows per layer; summing rounded expert segment lengths gives median 9,472 rows. These are three different quantities; dividing valid rows by rounded rows is not a measured model utilization. With more active experts, rounding and required expert weight reads grow together. Pearson correlation with active count is 0.984/0.985 for FC1/FC2. Median latencies from the lowest to highest active-expert quartile are 119→184 and 49→74 microseconds.

Holding each route and tensor values fixed in a four-weight-bank CUDA Graph replay isolates the 128→64 alignment change (including the associated kernel tiling). Four real decode positions × two projections. FC1 elapsed time fell 10.5–13.1%, FC2 fell 12.0–15.2%. All routed BF16 outputs in the compared banks matched bit for bit. The replay uses synthetic FP8 weights and activations, not checkpoint weights. No patched HTTP speedup was measured.

Reproduce: reconstruct prompts using ../arena-main/sample.py. Apply experts.patch and runner.patch to the wheel's experts/deep_gemm_moe.py and gpu/model_runner.py and mount those files as indicated by run.sh. Decompress routes.jsonl.gz and run analyze.py to regenerate decode-routes.npz. Run compare.sh with the same wheel image. traces/ contains the instrumented service trace and FC1/FC2 replay traces. The previously measured ordinary chat C16 trace is in ../arena-main.

The SM120 alignment step-down policy is already under discussion in [DeepGEMM #18](https://github.com/vllm-project/DeepGEMM/pull/18). This record provides diagnostic evidence, not a second policy-change PR.

Nsight Compute 2025.3.1 profiled one real route (step 7, layer 7, 89 active experts) replayed with fixed synthetic tensors. Kernel replay, cold cache, one launch per cell. Decimal MB below are hardware traffic counters for all reads/writes. They do not isolate weights. At 89 experts, one read of each selected FP8 weight matrix alone would span 186.65 MB for FC1 and 93.32 MB for FC2.

| Projection | Align | DRAM read MB | DRAM write MB | DRAM throughput % of peak sustained | Kernel µs |
|---|---:|---:|---:|---:|---:|
| FC1 | 128 | 211.68 | 10.85 | 83.49 | 167.04 |
| FC1 | 64 | 199.90 | 8.51 | 87.58 | 149.15 |
| FC2 | 128 | 99.97 | 6.74 | 77.83 | 85.95 |
| FC2 | 64 | 97.02 | 0.99 | 84.58 | 72.64 |

Interpretation: the long padded layout is measurable overhead, but halving alignment leaves most reads intact. On this replay, substantial expert-weight traffic and reduced overhead with smaller tiles coexist. The counter sample does not establish a device-wide or all-workload bottleneck.

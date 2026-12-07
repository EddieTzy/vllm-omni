# Qwen4 FP8 routed expert backend on RTX PRO 6000

Same official real checkpoint and runtime as the parent baseline. SM120, TP1, text only workload, no MTP. We compare the stock auto selection with the stock explicit Triton MoE backend. These are existing configuration choices. Upstream [#58989](https://github.com/vllm-project/vllm/pull/58989) already proposes changing the default for this platform and quantization.

The order was Triton, auto, auto, Triton. Each boot warms once, then measures five independent offline LLM.generate calls per batch size; all use the same deterministic synthetic 64-token prompts and generate exactly 64 tokens per row with greedy sampling. C1 takes the first prompt of the C8 set. The tables report medians per boot. No performance samples were dropped from the five measured calls, including occasional slow calls. Profiling is outside the measured windows.

| Batch | Pair | Auto (ms) | Triton (ms) | Auto → Triton output tok/s | Change |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 513.9 | 461.4 | 124.5 → 138.7 | +11.4% |
| 1 | 2 | 515.4 | 459.7 | 124.2 → 139.2 | +12.1% |
| 8 | 1 | 913.6 | 751.0 | 560.5 → 681.7 | +21.6% |
| 8 | 2 | 872.7 | 856.0 | 586.7 → 598.1 | +1.9% |

In the pinned image, TritonOrDeepGemmExperts selects DeepGEMM whenever is_deep_gemm_e8m0_used() is true. The auto boot log confirms E8M0 was enabled and the matched C8 trace shows DeepGEMM. The explicit Triton boot logs TritonExperts for all 40 routed layers. In six full-width pure decode iterations, the 480 expert projection calls total 27.81 ms in auto vs 22.76 ms in Triton. Summed GPU kernel time across those windows was 77.70 vs 68.09 ms. These are single profile measurements and do not control for differences in autoregressive trajectories.

Output token IDs are included in the four JSONL files. C1 is stable within each backend, but auto and Triton agree only on the first generated token for this prompt. C8 also shows differences between repeated runs of the same backend. These free-running tests establish neither equivalent model quality nor an accuracy regression. They are not fixed-route operator timings. Do not pool the two C8 speedups as a production forecast.

Run report.py and trace_summary.py to reproduce the comparisons. The two compressed PyTorch traces can be opened in Perfetto.

A separate auto-backend run captured per-token top-8 expert IDs. The auxiliary-output connector required prefix caching for this run, which used eight distinct prompts once. Across 16 logical decode positions and 40 layers, eight requests generate 64 expert assignments at each layer and position. The median number of distinct experts was 40 of 256 (10th/90th percentiles 30/49, range 17–58). Of 40,960 assignments, 17,281 (42.2%) were the sole assignment to that expert in that layer and logical position. Counts group by logical token position, not verified physical scheduler batch. This illustrates sparse expert occupancy without attributing the backend speed difference to a single mechanism.

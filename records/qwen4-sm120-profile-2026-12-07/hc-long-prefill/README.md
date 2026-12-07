# Qwen4-35B-A3B-FP8 HyperConnection up projection and gate mix on SM120

The existing Triton kernel computes the up projection and immediately applies the four-stream sigmoid mix, avoiding a temporary BF16 gate tensor of 16 KiB per token. Main dispatch a3e7c0ea8db0 uses a separate small-M kernel on SM12x up to 32 rows. The SM90/SM80 Triton path is present upstream. The experiment tests the TP1 hidden=2048, rank=256 projection on a single RTX PRO 6000 Blackwell Server Edition. Prototype threshold: 512 scheduled tokens.

bench.py uses synthetic BF16 weights and activations, four independent banks, CUDA graphs, warmup and repeated ABBA timing. The existing Triton chain was faster than linear plus gate_mix at every sampled M >=512, ranging from 1.14x to 1.78x. The checked first bank at each of nine sizes matched exactly. This is operator-level timing. The Perfetto trace at M=3072 shows three baseline GEMMs and three gate-mix launches, and three candidate fused launches.

The test image is vllm/vllm-openai:qwen4, f247de72b. The serving comparison changes only the dispatch in candidate.patch. For this experiment the ASTs for hc_gate_mix, hc_up_gate_mix_triton, and its Triton kernel match the checked main snapshot. Other changes between the older image and main may affect whole-model results.

Related upstream work: [SM12x small-M dispatch](https://github.com/vllm-project/vllm/pull/71783), [SM100 long-prefill fusion](https://github.com/vllm-project/vllm/pull/64898).

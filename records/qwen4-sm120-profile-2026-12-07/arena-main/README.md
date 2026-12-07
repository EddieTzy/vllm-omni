# Qwen4 Arena first-turn workload, main 6c22c50e2

RTX PRO 6000 Blackwell Server Edition, TP1, official Qwen4-35B-A3B-FP8, default MoE, latest main at experiment start. Installed the official wheel for 6c22c50e23c20b2fe80ee912246b2e1a377a91ec into the existing qwen4 image without replacing other packages. The GPU-backed server loaded the checkpoint and served all requests. Greedy chat completions, default chat template, prefix caching on with a separate cache salt per concurrency, maximum model length 8192, GPU utilization .85, maximum 32 sequences. One service startup for all unprofiled workloads. Per-step timing instrumentation affects the latency baseline.

Recreate prompts via sample.py with train.csv from [Arena human preferences](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k/tree/18c298340948c0e7f7727399fd459cca6ce0ca6f). CSV SHA256 0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2. Sample 64 comparisons from all 57,477 records using seed 4711; take the original first user message. No length filter, padding, continuation, or artificial min_tokens. Closed-loop HTTP: saturated initial clients and immediate replenishment on completion. No production arrival timestamps. C1 subset is the first 16; C4 and C16 replay the same 64. max_tokens=2048: 5/16, 23/64 and 23/64 hit this cap respectively. TTFT is measured to first nonempty reasoning or answer text. No profiler in these measurements. JIT warmup warnings occurred during measured service, so baseline latency is descriptive.

| Clients | Steps with padded rows >=512 / total | Eligible steps' share of all measured forward time | Output tok/s | Median TTFT |
|---|---:|---:|---:|---:|
| 1 | 0 / 21,957 | 0% | 169.52 | 33.32 ms |
| 4 | 1 / 21,296 | 0.199% | 436.30 | 45.35 ms |
| 16 | 2 / 6,334 | 0.241% | 785.76 | 156.74 ms |

Times are measured by nonblocking CUDA stream events around the whole model forward, assigned to workload windows by start timestamp. This bounds the fraction of recorded forward time in the eligible steps; HC up/gate mix is only a subset. No candidate HTTP A/B was run. For this workload, retire the SM120 long-prefill HC performance candidate. This result does not estimate performance for long-document workloads.

Reproduction: install wheel using Dockerfile, extract model_runner.py from it, apply diagnostic.patch and mount the resulting file as diagnostic.py. Run start.sh and client.py, then gunzip steps.tsv.gz and run analyze.py on the artifacts. Capture is separate on an unmodified worker, using profile.sh and capture.py.

### New decode hotspot on real prompts

The separate rank-0 trace recorded 44 annotated pure-decode steps with 16 active rows per step. Within these windows the two routed-expert FP8 DeepGEMM projection kernels account for 34.20% and 13.37% of summed kernel durations. Summed kernel time includes overlap across streams. These figures neither measure endpoint speedup nor cover other loads. The gated delta-rule recurrence accounts for 6.10%. The full 57,552-kernel trace includes additional work outside those windows. The scripts trace_report.py and trace_summary.py reproduce each breakdown from the trace under traces/. This capture is a diagnosis; no decode implementation change was tested.

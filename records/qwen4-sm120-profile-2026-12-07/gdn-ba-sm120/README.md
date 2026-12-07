# GDN B/A projection on SM120

Status: covered upstream by [vLLM #71869](https://github.com/vllm-project/vllm/pull/71869). The archived online trace used an earlier image. No new PR or HTTP speedup claim. The HTTP comparison against that old base was stopped once upstream coverage was confirmed.

The target SM80 WMMA kernel uses grid (4,1,1). In 25 pure decode steps there are 750 launches, exactly 30 per step, matching the 30 linear-attention layers. Official checkpoint B/A weights are BF16, merged to (64,2048). On steps with eight active rows the kernel averaged 43.12 µs, of which 6.28 µs overlapped no other profiled GPU kernel. Overlap does not establish the critical path. Run overlap.py on the trace files in the sibling online-c8 and base profile directories.

bench.py rotates three checkpoint B/A weights, uses seeded synthetic activations, CUDA Graph replay and ABBA timing. micro.jsonl contains timings in µs per projection on one RTX PRO 6000. Rows 1/4/8/16 were measured. The candidate configuration regressed at 16 rows. The attempted 32-row direct call was rejected by the kernel's 1..16 API; the archived script limits the sweep to supported sizes. Rows here are operator input rows, not HTTP concurrency.

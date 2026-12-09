# Request-stage and DiT block mask diagnostic
The completed 12-request comparison, stage breakdown and traces are in [results.md](results.md). Earlier recovery notes below describe intermediate runs.

The stock mask expands a shared positional difference tensor to batch and attention heads, then compares and intersects the materialized masks independently at each layer. The proposed diagnostic retains the first batch/head slice before comparisons and relies on SDPA broadcasting. This does not change the layer-specific backward/forward window. Source: Qwen2_5OmniToken2WavDiTModel._create_block_diff and DiTDecoderLayer.forward in the Transformers Qwen2.5-Omni model.

The prior eager DiT trace has GPU kernel duration attributed through CPU launch correlation: 59.05 ms copy and 27.14 ms fill under SDPA constant padding, 38.02 ms where under SDPA, and 75.85 ms FP32 attention. One invocation only. 72 CPU mask-value oracle cases pass for the four left/right window choices. GPU audio parity, backend behavior and latency need measurement.

stage_mask.py uses the parent directory's default.py and mounted /study directory, measures the same warmup and first three randomly selected requests with alternating eager/compact order, and synchronizes at stage boundaries. profile_mask.py uses the parent profile_decode.py and default.py for an independent trace. stage_summary.py reads completed rows from mask-stage.jsonl. The benchmark SSH connection to the RTX PRO 6000 closed after model load, before results were retrieved. Check the existing remote directory ~/omni-pr-eval/omni-real for mask-stage.jsonl, mask-stage2.log and diffmask-*.json.gz before retrying. No verified new GPU timings are available in this record.

## Reboot recovery

The earlier attempt saved only the two warmup rows (ID 1046). The baseline and compact paths both returned 34.16 s of matching PCM and text. Warmup Token2Wav took 7.897 s and 4.492 s respectively. The baseline ran first after loading the model. Do not include these numbers in performance aggregates.

On reconnection, the RTX PRO 6000 was idle. A detached container named q25-mask-restart was launched to time all 12 preselected requests with a fresh warmup, then collect independent diffmask traces. stage_restart.py writes the new run to mask-restart.jsonl. Avoid launching a duplicate. Inspect the container status and this file in ~/omni-pr-eval/omni-real on reconnect. The last available progress log was from checkpoint loading. SSH subsequently became unreachable, before the local collector obtained any formal pair. This note does not establish that the host shut down.

# Higgs audio decode graph follow-up

Exploratory screen on the E branch, 8be30737d. C is disabled throughout. Use the [candidate comparison](../candidates/) for software, processor, corpus and host details. This study measures two additional changes on a single RTX PRO 6000:

* E ordinary = existing MRv2 audio graph with host check of last_sampled_tokens.
* E reuse (E2 optimization) = reuse the async output's CPU token array after copy_event.query() succeeds. Reindex by request ID. Only a single emitted audio token can take the fast path. Pending copies fall back to the original guard. This tests the mechanism in synchronous scheduling. The diagnostic retains the output arrays on both arms. A production version would need explicit invalidation on resume and cancellation, including reused request IDs.
* G ordinary (E3 optimization) = put the audio embedding lookup and codebook reduction inside graph replay. Write the latest integer frame per row instead of a hidden vector to the persistent input buffer.
* G reuse = both changes.

Four fresh launches in E, G, G2, E2 order. **A trailing 2 in filenames means the second boot**, not the optimization. Each boot starts with warmup, 64 real C32 shadow requests and four pairs of seeded C1 controls. The timed requests are four phases of 128 PCM and 128 whole WAV responses at continuously replenished C32. The reuse toggle is selected only at multi-token prefill after draining the previous phase. Order ordinary/reuse/reuse/ordinary, reversed on the second boot of each graph type. Same 64 texts rotated by 32 on the second half. Both clients use async_chunk=true. No per-request seed for timed requests. No profile during timed phases. The old and new token checks run side by side during shadow only. Probe instrumentation is unsuitable for a shared server.

For reproduction use two disposable checkouts Esrc, Gsrc at the E revision with the same aligned processor as the parent experiment (#12340). In each case run python build.py E or python build.py G once in their parent directory. Set /data/h2next15 in build.py to that directory as visible from the server. Set model and tokenizer paths in graph.yaml and bench.py. Launch the corresponding server with graph.yaml as in the previous study on port 19882. Create a file named phase containing ordinary before launch. From the parent run python bench.py E > E.jsonl, substituting the boot label. Save CHECK lines from each worker log and the two traces per boot before restarting. The guard tests in bounds.py use synthetic metadata against a built model_state.py, not a live scheduler preemption test.

Run python report.py E G G2 E2 for boot results and python compare.py E G G2 E2 for equally weighted phase means. Aggregate columns are generated audio seconds/s, requests/s, mean request RTF, mean latency (s) and first PCM (s, zero placeholder for WAV). True denotes streaming. Use python verify.py to recompute shadow agreement and seeded PCM hashes. No ASR assessment in this screen.

Open the eight sanitized *.json.gz files in Perfetto. Each comes from a separate 48-request phase after timing. Run python trace.py *.json.gz and python wait.py *.json.gz. The latter prints complete intervals, mean interval (µs), time to graph launch, host launch duration, summed post-launch stream synchronization time, summed stream synchronization time and sync count per interval. These short profiler windows are not throughput benchmarks. CPU annotations include instrumentation overhead.

## Decision

Keep E unchanged. No PR from this screen. Average of four phases per variant per format:

| Variant | PCM audio s/s | Mean first ms | Mean RTF | Mean total ms | WAV audio s/s |
|---|---:|---:|---:|---:|---:|
| E | 52.32 | 771 | 0.557 | 2320 | 50.33 |
| Host reuse | 45.50 | 900 | 0.643 | 2689 | 46.21 |
| In-graph embedding | 49.45 | 817 | 0.593 | 2519 | 47.57 |
| Both | 49.24 | 807 | 0.584 | 2455 | 47.84 |

For E with ordinary embedding, the two 20-step profiles per guard average 464 µs for the original check vs 100 µs for reuse. A CUDA event query replaces the blocking copy in those windows. The mean guard-entry to graph-launch interval was 2.79 vs 2.78 ms on one boot and 3.36 vs 5.27 ms on the other. The profiles cannot establish why the service slows down. The in-graph embedding comparison is across independent boots with substantial variance. These observations do not predict production slowdowns of fixed size.

All 1,304 shadow comparisons agreed, covering 26,293 rows. All eligible checks here returned true, so the negative cases rely on bounds.txt. The four seeded texts produced a single PCM hash per text across the four boots and both modes. The timed runs used stochastic sampling. Compare only within this screen, not against prior experiments with other traffic or diagnostic hooks.

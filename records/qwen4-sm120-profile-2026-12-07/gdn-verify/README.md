# Qwen4 MTP target GDN verification on SM120

Follow-up to the Arena HTTP trace in ../arena-mtp. That trace attributed 8.32% of summed target verify kernel time to the fused post-conv GDN kernel. This directory measures that operator in isolation. No new HTTP benchmark was run.

RTX PRO 6000 Blackwell 96GB, image q4-main:6c22c50e. Seeded synthetic BF16 input, FP32 state, H=16, HV=32, K=V=128, sigmoid gate. Each request has three positions and independent randomly selected slots, with an accepted length of 1 to 3. Real request arrivals, ragged lengths, and scheduler padding are outside this benchmark. Multiple state banks rotate through a CUDA graph. Median CUDA event time per invocation. The two arms reuse banks in timing, so recurrent values evolve. Accuracy comparisons use independent cloned initial state. One process per sweep.

| Requests | Native CUDA µs | Existing Triton µs |
|---:|---:|---:|
|1|10.63|13.12|
|4|23.56|26.13|
|8|49.09|50.10|
|16|97.14|96.93|
|32|192.91|192.02|

Four additional tile/warp combinations checked at B4/16/32. Best B32 tile was 191.68 µs against 192.64 native, a 0.5% difference. No consistent advantage. See tiles.log and Perfetto traces for each tested batch. Outputs and all slot states passed the tile sweep's tolerance check. No service-level speedup claimed.

| B16 positions per request | DRAM read MiB | DRAM write MiB | DRAM % sustained peak | kernel µs |
|---:|---:|---:|---:|---:|
|1|32.41|0.08|64.02|33.38|
|2|32.79|13.21|72.06|41.98|
|3|33.16|30.77|76.26|55.14|

NCU counters cover an isolated launch after cache control. Stores remaining in L2 need not appear as DRAM writes during that launch. Different cache conditions prevent direct latency comparison with rotating-bank graph replay. State payload alone implies one 32 MiB logical read and three 32 MiB logical writes at B16 width 3. Future designs that defer state materialization must preserve the accepted-prefix state across steps and account for any extra computation and traffic. This sweep provides no case for switching the NVIDIA backend.

Run bench.py time and tiles.py in the image with this directory mounted at /work. counters.sh records the NCU width sweep on the benchmark host. The gzipped Chrome traces open in Perfetto, and gdn-width.ncu-rep opens in Nsight Compute.

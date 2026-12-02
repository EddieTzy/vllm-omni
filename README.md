# Stable Audio 3 inference checkpoint comparison

Implementation base f0e6d4ec7ba43449a6686a968c82c1603fd5eb3c and candidate 31539e63593dce33b2e88d58a64a07b1b20cd107.

The two listening samples are from direct pipeline inference with the exact base and candidate sources, stereo 44.1 kHz PCM16, 6 seconds. Both used seed 42 and 50 denoising steps. The sample generator is in audio.py. The baseline and candidate are independently generated.

Raw measurements from the earlier A/B at 304a7cc are in sa3-checkpoint.json (exact transformer change, pipeline elapsed time), sa3-http.json and sa3-followup.json (HTTP receiving the final WAV; the candidate sets the equivalent no-grad checkpoint flag at the call site). The same resident service executed four warmed pairs per scenario, alternating order. For a single request divide wall time by requested audio seconds to obtain RTF. For four clients, use each row's latency for individual RTF and the overall wall time for group completion. RTX PRO 6000 Blackwell 96 GB, vLLM 0.34.0, Stable Audio 3 medium-base, BF16 DiT, guidance 7. The performance measurements exclude profiling and are independent of the listening sample regeneration.

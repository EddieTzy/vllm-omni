# Higgs Audio v2 codec sampler

From a checkout of EddieTzy/vllm-omni at ad1890bd87c657ba813a2b9dd0055b72ebd75f59, place bench.py in the checkout root. Use vLLM 0.35.0 and PyTorch 2.14.0+cu132 with one RTX PRO 6000 Blackwell Server Edition. Another service was resident with zero reported GPU utilization at launch. No exclusive GPU reservation.

```bash
git show 5413505b71a2d1a18d05f03b999f92d7a92b04d3:vllm_omni/model_executor/models/higgs_audio_v2/higgs_audio_v2_talker.py > base_talker.py
PYTHONPATH=. OMP_NUM_THREADS=1 python bench.py
PYTHONPATH=. OMP_NUM_THREADS=1 python -m pytest -q -o addopts= --noconftest tests/model_executor/models/test_higgs_audio_v2_sampling.py tests/model_executor/models/higgs_audio_v2/test_{nucleus,delay_pattern_mask}.py --tb=short
```

Each line in times.txt gives row count, arm, median and five individual synchronized loop averages in microseconds per draw. Each loop makes 100 calls, with 20 warmup draws per arm before ABBA for each shape. Inputs are synthetic BF16 tensors with width 1026. Each shape also checks sample IDs and RNG state. These are kernel path measurements including Python and host overhead, not serving metrics. The parent folder contains separate historical serving experiments.

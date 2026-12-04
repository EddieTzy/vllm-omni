# 2026-12-04 推理实验

- **IndexTTS2 · 拆分固定条件投影** 默认 CFG 下，256 帧两轮约快 0.3%，768 帧两轮结果方向不同。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/6522d98e9453b5c19ac6e4dfb8b9b9e082efcb8c/benchmarks/indextts2-cfm-condition-projection)

- **IndexTTS2 · WaveNet 五点卷积布局** 256 帧 CFM 两轮快 25.9% 和 25.4%；768 帧快 2.0% 和 1.4%。C1 HTTP 短句首轮快 5.1%，复测慢 1.9%，长句持平。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/0182ff471469a22ba8f7cd883bb27b055976b42a/benchmarks/indextts2-wavenet-conv-layout)

# 2026-12-04 推理实验

Nemotron VoiceChat 的 Talker 输入合并已有开放的 [#11567](https://github.com/vllm-project/vllm-omni/pull/11567)，本轮跳过。Stable Audio 3 的 checkpoint 实验已记录在 [#11544](https://github.com/vllm-project/vllm-omni/pull/11544)，后续 RoPE 对照在双方均关闭推理 checkpoint 的条件下运行。

- **IndexTTS2 · 拆分固定条件投影** 默认 CFG 下，256 帧两轮约快 0.3%，768 帧两轮结果方向不同。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/6522d98e9453b5c19ac6e4dfb8b9b9e082efcb8c/benchmarks/indextts2-cfm-condition-projection)

- **IndexTTS2 · WaveNet 五点卷积布局** 256 帧 CFM 两轮快 25.9% 和 25.4%；768 帧快 2.0% 和 1.4%。C1 HTTP 短句首轮快 5.1%，复测慢 1.9%，长句持平。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/0182ff471469a22ba8f7cd883bb27b055976b42a/benchmarks/indextts2-wavenet-conv-layout)

- **IndexTTS2 · 点卷积跳过零宽度填充** 256 帧 CFM 两轮快 0.43% 和 0.47%，768 帧快 1.85% 和 0.78%；所测 mel 逐元素相同。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/974d27fcbd1861ae763c55de11e0678b0997b643/benchmarks/indextts2-wavenet-zero-pad)

- **IndexTTS2 · Stage 0 单行解码位置嵌入** C1 短句平均耗时 621.3 → 654.3 ms，长句 1816.3 → 1698.7 ms。长句六组交替对照中三组快、三组慢，未证实可重复的端到端收益。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/a948173f953c055a936380ed0f7020ad40979260/benchmarks/indextts2-singleton-decode-position)

- **Stable Audio 3 medium-base · 等长自注意力复用 RoPE 正余弦** 两次独立启动，同进程逐请求交替 A/B，共 168 个有效请求。C1 无探针配对 HTTP 耗时降低 9.8%、9.4%、8.7%，三个场景各 6/6 块更快。分段计时定位到 DiT，固定 seed 的 WAV 逐字节一致。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/92534f14cc2768a3c8392155bcab2c7e01553239/benchmarks/stable-audio-3-self-attention-rope/paired-service)

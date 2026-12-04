# 2026-12-04 推理实验

Nemotron VoiceChat 的 Talker 输入合并已有开放的 [#11567](https://github.com/vllm-project/vllm-omni/pull/11567)，本轮跳过。Stable Audio 3 的 checkpoint 实验已记录在 [#11544](https://github.com/vllm-project/vllm-omni/pull/11544)，后续 RoPE 对照在双方均关闭推理 checkpoint 的条件下运行。

- **IndexTTS2 · 拆分固定条件投影** 默认 CFG 下，256 帧两轮约快 0.3%，768 帧两轮结果方向不同。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/6522d98e9453b5c19ac6e4dfb8b9b9e082efcb8c/benchmarks/indextts2-cfm-condition-projection)

- **IndexTTS2 · WaveNet 五点卷积布局** 256 帧 CFM 两轮快 25.9% 和 25.4%；768 帧快 2.0% 和 1.4%。C1 HTTP 短句首轮快 5.1%，复测慢 1.9%，长句持平。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/0182ff471469a22ba8f7cd883bb27b055976b42a/benchmarks/indextts2-wavenet-conv-layout)

- **IndexTTS2 · 点卷积跳过零宽度填充** 256 帧 CFM 两轮快 0.43% 和 0.47%，768 帧快 1.85% 和 0.78%；所测 mel 逐元素相同。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/974d27fcbd1861ae763c55de11e0678b0997b643/benchmarks/indextts2-wavenet-zero-pad)

- **IndexTTS2 · Stage 0 单行解码位置嵌入** C1 短句平均耗时 621.3 → 654.3 ms，长句 1816.3 → 1698.7 ms。长句六组交替对照中三组快、三组慢，未证实可重复的端到端收益。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/a948173f953c055a936380ed0f7020ad40979260/benchmarks/indextts2-singleton-decode-position)

- **Stable Audio 3 medium-base · 等长自注意力复用 RoPE 正余弦** C1 配对 HTTP 耗时降低 8.7%～9.8%。固定实现补测 384 条并发请求，6s/8、6s/50、30s/50 各按 C4/C8 排列，音频吞吐变化 +9.4%、+5.7%、+11.4%、+12.9%、+13.3%、+13.3%。当前服务每次 pipeline 执行一个提示。 [数据、脚本和时间线](https://github.com/EddieTzy/vllm-omni/tree/2b5796b0dac277a374d0d1fcad4733fa567f2ab0/benchmarks/stable-audio-3-self-attention-rope/fixed-load)

- **Stable Audio 3 请求合批** C2 等长请求真实合批。6 秒音频 8/50 步，两条全部交付的中位时间从 0.573/3.129 秒降至 0.293/1.509 秒。seed 隔离通过，B1/B2 波形存在差异，音质仍需评估。 [数据、音频和时间线](https://github.com/EddieTzy/vllm-omni/tree/e6f03b7706de16fc25511c99cff40ddd0e0514a7/benchmarks/stable-audio-3-request-batch)

- **Stable Audio 3 B2 验证** 24/24 同伴隔离通过；C1 等批实测额外延迟 7.5 ms。[音频、逐样本质量和调度记录](https://github.com/EddieTzy/vllm-omni/tree/da132508e9ced98d50d87c95337639650d01a6e1/benchmarks/stable-audio-3-request-batch/validation)

- **Stable Audio 3 动态组批扩展性** 6 秒音频扩至 C128；8 步吞吐在 C32–64 进入平台，50 步在 C16–32 接近平台。晚到请求等待下一批。 [实际批大小、延迟、吞吐与 trace](https://github.com/EddieTzy/vllm-omni/tree/afb2262083df69a0e08130009c5c16ddc90e87b8/benchmarks/stable-audio-3-request-batch/scaling)

- **Stable Audio 3 混合时长** 错峰混排 6/10/15/30 秒，8 req/s 实际合批 17/72，吞吐 +14.5%；各请求时长唯一时合批 0/144，吞吐下降 2.7%～3.0%。 [逐请求数据和 Perfetto 时间线](https://github.com/EddieTzy/vllm-omni/tree/55276a21bd22cad44013de5c1aed743ae242a34b/benchmarks/stable-audio-3-request-batch/mixed)

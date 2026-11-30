# CosyVoice 3 HiFT 流式服务性能对照

参照已合并的 [Higgs v2 #11068](https://github.com/vllm-project/vllm-omni/pull/11068) 的 RTX PRO 6000 固定波次复测，以及 [#11119](https://github.com/vllm-project/vllm-omni/pull/11119) 的逐请求 RTF 口径。#11068 在 B200 的 C16 测试另用了按语言分组、请求完成后补位的原生客户端，不能和固定波次混算。

- GPU 为一张 RTX PRO 6000 Blackwell 96 GB。启动顺序为原版、候选、候选、原版。每次启动依次测 C1、C4、C8、C16。Stage 0 和 Stage 1 调度上限分别为 64 和 8，两臂相同。
- 正式输入使用 Higgs 压测归档的同一个 public-corpus.json，SHA-256 为 de15e0ea37b0b743e3e9a8fa0db27a328e5969b594b3a0af7a1e5df773bdfb42。英文、中文各 32 条，交错排列。每档预热一整波（C 条），随后按原顺序测全部 64 条，每波等全部请求完成再发下一波。四次启动合计 1024 条正式请求。
- 使用 Higgs 原始 screen.py，更换服务模型和音色条件。CV3 使用固定参考音频及转录。两臂均未指定请求 seed。音频输出为 24 kHz 单声道 PCM16。与原客户端一致，计时期间在客户端本机写入 PCM。
- 原版/候选分别加载源自 01c7fe109 和 b8c2151de 的完整生产 codec 文件。其余部分复用同一服务镜像、之前准备的运行树和共用挂载。launch.json 记录实际运行配置。服务保留相同的请求日志，性能采集关闭 GPU profiler，每 200 ms 采样一次显存。
- 吞吐为每档总输出音频时长除以测量墙钟时间。RTF 为逐请求端到端耗时除以对应音频时长后取平均。首包为 HTTP 客户端首次收到非空 PCM 的时间。连续性按仓库 compute_continuity_stats 计算，以首个音频块开始播放，最大缺音时间不超过 100 ms 计作通过。每次启动先独立统计，再分别平均原版和候选的两次启动值。
- 合成请求、逐块接收时刻与 PCM 保存在 GPU 主机 ~/zyb-fish-pr/results/cv3-hift-{arm}-c{c}/。相同 mel 的配对质量数据和 HiFT GPU trace 来自独立实验。公开 SeedTTS 短句不能代替持续数十秒的长句播放验证。

[上游性能 PR 预检](https://github.com/vllm-project/vllm-omni/blob/01c7fe109b6b0149daa056deb0b83e5540a2f732/.claude/skills/precheck-pr/references/checklists.md#performance-prs) · [上游 TTS 性能和正确性评审指引](https://github.com/vllm-project/vllm-omni/blob/01c7fe109b6b0149daa056deb0b83e5540a2f732/.claude/skills/review-pr/references/checks/perf-verification.md)

实测运行镜像 ID 为 170f88230e131cfd71ffe25cc82438b773371f6076bd8b9dcb1a9cae92af22a4，驱动 580.173.02。镜像内的包元数据为 vLLM 0.34.0、torch 2.14.0、transformers 5.22.0、FlashInfer 0.7.3 和 httpx 0.28.1。固定参考 WAV 的 SHA-256 为 6ee720e80eae86c98b2117e1bf7bc3cf2a89eba60625a3f7e5dfdbeb549a8c32。

stage-metrics.json 来自四次独立启动各 285 条服务端 OmniTiming 记录，逐档剔除预热，给出服务端字段的 P50 和最大值。两个阶段在流式模式下可重叠，日志记录的是请求在各阶段经历的时间，不能相加或解释为 HiFT 算子独占的 GPU 时间。

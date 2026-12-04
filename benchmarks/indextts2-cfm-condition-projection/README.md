# IndexTTS2 · 拆分固定条件投影

默认 CFG 下，256 帧两轮约快 0.3%，768 帧两轮结果方向不同。

官方权重、固定合成输入和噪声，12 步 CFM，BF16 与 DiT CUDA Graph。每次推理先投影不随步数变化的条件，每步只投影动态输入。两份 production JSON 各对应一次独立启动，ms 数组依次为基线、候选。未测 HTTP。

测量平台为单张 RTX PRO 6000 Blackwell 96 GB。时间线采用 PyTorch Profiler 的 Chrome JSON 格式，保留 CPU、CUDA 和事件关联，可用 Perfetto 打开。脚本保留实验容器内的挂载约定。

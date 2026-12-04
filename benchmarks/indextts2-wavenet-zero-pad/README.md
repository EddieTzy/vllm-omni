# IndexTTS2 · 点卷积跳过零宽度填充

256 帧 CFM 两轮快 0.43% 和 0.47%，768 帧快 1.85% 和 0.78%；所测 mel 逐元素相同。

修改 WaveNet 的条件投影和 8 个 residual/skip 层，仅在卷积宽度和步长均为 1 时跳过 reflect pad。每轮分别测 256 和 768 帧，计入完整 12 步 CFM。未测 HTTP。

测量平台为单张 RTX PRO 6000 Blackwell 96 GB。时间线采用 PyTorch Profiler 的 Chrome JSON 格式，保留 CPU、CUDA 和事件关联，可用 Perfetto 打开。脚本保留实验容器内的挂载约定。

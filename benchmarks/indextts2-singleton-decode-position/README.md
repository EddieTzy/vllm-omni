# IndexTTS2 · Stage 0 单行解码位置嵌入

C1 短句平均耗时 621.3 → 654.3 ms，长句 1816.3 → 1698.7 ms。长句六组交替对照中三组快、三组慢，未证实可重复的端到端收益。

对 MRv2 单个 decode 行，通过主机已有的 mel 位置直接 narrow 设备权重，省去位置索引的 H2D 和一次 embedding gather。其他 batch 走原有路径。本次使用 IndexTTS-2 官方权重和固定种子，采样时关闭 profiler。每种长度每个实现各 12 次 HTTP 计时，在同一进程以 ABBA 顺序交替；两条保存的基线音频均与各自候选逐字节相同。短句 trace 中 embedding、index_select 和 cudaMemcpyAsync 调用数各少 97 次；GPU kernel 累计 139.46 → 139.37 ms。基线最耗时的三个 GEMV kernel 共 92.54 ms，占 GPU kernel 时间约 66%。基线 talker 文件 SHA256 为 36d7f6003c67962ff9996ed606e1bf7eb4f50cbd71878c3f164fa93c441d5ed2。

测量平台为单张 RTX PRO 6000 Blackwell 96 GB。时间线采用 PyTorch Profiler 的 Chrome JSON 格式，保留 CPU、CUDA 和事件关联，可用 Perfetto 打开。脚本保留实验容器内的挂载约定。

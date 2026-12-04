# Stable Audio 3 medium-base · 等长自注意力复用 RoPE 正余弦

C1 HTTP 完整 WAV 中位耗时：6 秒音频 / 8 步降低 21.1%，6 秒 / 50 步降低 10.6%，30 秒 / 50 步降低 12.1%。三种条件的 WAV 均逐字节相同。

基线含 #11544 的推理 checkpoint 改动，源文件 SHA256 为 a5020b26197f7e6adb601a7cc36c33883b28383bb711c4f0eac9906a6785e1d1，对应提交 31539e63593dce33b2e88d58a64a07b1b20cd107。等长 self-attention 的 Q/K 使用同一频率表，复用 FP32 cos/sin，并去掉比例为 1 的乘法。在同一次 DiT forward 的层间复用，带独立 K 频率或异长的路径回到原来逻辑。直接 pipeline 和另起服务的 HTTP 都使用官方 medium-base 权重、单 GPU、CFG 7、固定种子 42；直接 pipeline 还提供负面提示词。每条件每实现预热后计时 6 次，按 ABBA 交替，HTTP 计到完整 WAV。单次服务启动和单一音乐提示限制了泛化。6 秒 / 50 步 HTTP 的三组配对中一组反向，另两种条件的三组均更快。直接 pipeline 三组耗时中位数分别降低 15.1%、8.4%、6.8%，相同条件下的 FP32 输出哈希相等。所附两份 trace 单独截取 6 秒 / 8 步的一次 DiT 注意力层调用，基线与候选分别有 39、32 个 GPU kernel。补丁包含同进程切换 A/B 的实验控制。未测高并发或其他权重。

测量平台为单张 RTX PRO 6000 Blackwell 96 GB。时间线采用 PyTorch Profiler 的 Chrome JSON 格式，保留 CPU、CUDA 和事件关联，可用 Perfetto 打开。脚本保留实验容器内的挂载约定。

### 重现 HTTP 实验

将本目录内容放入 GPU 主机的 `~/omni-pr-eval/sa3-dec4-rope/`。启动脚本读取 `~/omni-pr-eval/sa3-base` 中的官方权重和 `~/omni-pr-eval/sa3-pr-audio` 中上述提交的源码。可在实验目录中用以下命令生成独立挂载的测试模块，然后启动服务和客户端。权重目录和 vLLM 容器依赖与 `http.sh` 中的挂载对应。

```bash
patch -o http_transformer.py ../sa3-pr-audio/vllm_omni/diffusion/models/stable_audio_3/stable_audio_3_transformer.py < http-experiment.patch
bash http.sh
```

### 提交前的边界复查

CPU 上用同一份非零随机权重分别执行原版和实验版 Attention.forward，8 种形状与分支 × FP32/BF16 共 16 组，每组连续执行候选两次，输出均逐元素相等。包含单位置、batch=2、Q/K 异长的两个方向、独立 K 频率、三维频率和关闭 RoPE。旋转维度 16，head 维度 32。结果中的 reused 表示本次调用后表已填充；该字段不计数命中次数。[脚本](check_attention_boundaries.py) · [结果](cpu-boundaries.json)

等长 cross-attention 若没有专属 K 频率也会进入实验快路径。正式版本应明确用 self-attention 条件约束入口，并添加测试断言 cross-attention 回退。生产改动还需移除 A/B 文件开关和 ContextVar，验证不同 forward 的表生命周期、differential attention、训练或梯度路径，并在最终提交上复核 GPU 收益。

最终实现、独立启动复测、回归测试和完整 DiT trace 见[正式实现复核](final-head/README.md)。

后续同进程交替 A/B 及单独启动的无探针复核见[配对实验](paired-service/README.md)。

[C4/C8 固定版本对照、RTF、端到端延迟与实际 batch](fixed-load/README.md)

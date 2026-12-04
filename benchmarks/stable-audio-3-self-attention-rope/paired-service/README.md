# Stable Audio 3 RoPE 同进程交替复核

比较 [候选 cd5a4ec](https://github.com/EddieTzy/vllm-omni/commit/cd5a4ec85e665edf8cb9d4cbb0ad3ed4bb8a9fd0) 与父提交 31539e6。两侧均已在推理时关闭 activation checkpoint。使用单卡 RTX PRO 6000 Blackwell 96 GB、官方 medium-base、C1、eager、guidance 7、同一提示词与 seed 42。客户端记录收到完整 WAV 的耗时。

### 上轮反转的位置

将上轮四次独立启动的 HTTP 请求依次匹配到服务端 OmniTiming 和最终去噪进度行。仅看基线 A1 与 A2 的 6 秒 / 8 步场景，HTTP 中位数为 322 与 491 ms，engine 约为 310 与 480 ms，去噪循环约为 280 与 425 ms。后者由步数除以最终 tqdm 速率估算。主要波动已出现在去噪阶段。上轮没有同时间的主机竞争与时钟数据，无法进一步归因。[逐请求数据](prior-stages.json)

### 配对方法

每次服务启动后，两种实现共享同一个模型实例、权重、worker、依赖、缓存和端口。在每个串行请求进入 pipeline 时，诊断脚本选择基线或候选提交的 Attention、TransformerBlock 和 ContinuousTransformer 三个原始 forward。每个场景双侧各预热一次。随后每个测量块连续发同场景四个请求，基线与候选顺序在 ABBA 和 BAAB 间轮换，每轮打乱三个场景的顺序。块内两条基线及两条候选分别求均值，耗时下降百分比按块计算并取中位数。表内毫秒数另按各侧所有有效请求取中位数。RTF 是完整请求耗时除以生成音频时长。

第一次启动在每次 ContinuousTransformer.forward 前后记录同一 CUDA stream 上的 event，并在 pipeline 返回前同步。DiT 时间包含该段执行期间的 stream 空闲间隙；HTTP 与 DiT 的差值还含调度、其他模型计算、音频编码及传输。第二次启动只在请求入口切换实现，测量期间移除 CUDA event 和额外同步。完整 DiT 的两个 profiler 采样安排在所有计时结束后。

### 分段诊断

| 音频 / 步数 | 指标 | 基线 ms | 候选 ms | 配对耗时降低 | 候选更快的块 |
|---|---|---:|---:|---:|---:|
| 6 s / 8 | http | 309.9 | 284.1 | 8.4% | 8/8 |
| 6 s / 8 | dit | 258.3 | 231.1 | 10.6% | 8/8 |
| 6 s / 8 | pipeline | 299.0 | 272.6 | 8.7% | 8/8 |
| 6 s / 8 | residual | 52.7 | 52.8 | -0.3% | 4/8 |
| 6 s / 50 | http | 1747.7 | 1573.9 | 10.2% | 8/8 |
| 6 s / 50 | dit | 1622.4 | 1448.6 | 10.9% | 8/8 |
| 6 s / 50 | pipeline | 1735.5 | 1562.0 | 10.2% | 8/8 |
| 6 s / 50 | residual | 123.6 | 124.3 | 0.5% | 6/8 |
| 30 s / 50 | http | 1738.1 | 1564.6 | 10.5% | 8/8 |
| 30 s / 50 | dit | 1554.7 | 1382.2 | 11.8% | 8/8 |
| 30 s / 50 | pipeline | 1705.4 | 1532.4 | 10.7% | 8/8 |
| 30 s / 50 | residual | 184.1 | 184.1 | 0.1% | 4/8 |

### 关闭探针的 HTTP 复核

| 音频 / 步数 | 指标 | 基线 ms | 候选 ms | 配对耗时降低 | 候选更快的块 |
|---|---|---:|---:|---:|---:|
| 6 s / 8 | http | 326.4 | 295.2 | 9.8% | 6/6 |
| 6 s / 50 | http | 1787.6 | 1629.9 | 9.4% | 6/6 |
| 30 s / 50 | http | 1824.8 | 1658.1 | 8.7% | 6/6 |

全部 168 个有效请求及两次启动的预热、末尾的 profile 请求中，每个场景生成的 WAV 都有同一 SHA-256。客户端验证了双声道、44.1 kHz 及精确帧数。

基线完整一次 DiT 前向中，aten::cos 共 48 次，aten::sin 共 48 次。[Perfetto trace](plain/dit-0.json.gz)

候选完整一次 DiT 前向中，aten::cos 共 1 次，aten::sin 共 1 次。[Perfetto trace](plain/dit-1.json.gz)

[各测量块明细](summary.json) · [性能计算](analyze.py) · [分段请求](timed/http.jsonl) · [服务端分段计时](timed/stages.jsonl) · [独立复核请求](plain/http.jsonl)

复现时，在上一级 final-head 实验使用的主机布局内，将 timed 和 plain 分别复制到 ~/omni-pr-eval/sa3-rope-paired 与 ~/omni-pr-eval/sa3-rope-confirm，保留 sa3-rope-final 中的两份已验证源码，再依次在空闲 GPU 上运行对应 serve.sh。每次复现使用新的输出目录或先归档旧的 stages.jsonl。两个 gpu.csv 均为每秒设备遥测；固定 C1、固定提示的结果覆盖本次三个时长 / 步数组合。

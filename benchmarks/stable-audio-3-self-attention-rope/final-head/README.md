# Stable Audio 3 medium-base 正式实现复核

候选 [cd5a4ec](https://github.com/EddieTzy/vllm-omni/commit/cd5a4ec85e665edf8cb9d4cbb0ad3ed4bb8a9fd0) 与其父提交 [31539e6](https://github.com/EddieTzy/vllm-omni/commit/31539e63593dce33b2e88d58a64a07b1b20cd107) 对照。两侧都包含推理关闭 activation checkpoint 的改动。每次 ContinuousTransformer 前向用当前频率生成一次正余弦表，同次前向的所有 self-attention 层共享；两次前向之间重新计算。

单张 RTX PRO 6000 Blackwell 96 GB，C1。固定同一提示词、seed 42、guidance 7，服务分别重启，顺序 A1、B1、B2、A2（A 为基线）。每次启动按同一顺序测三个场景，每场景首个请求预热，后四个计时。每侧每场景合计八个有效样本。耗时从客户端发出请求到收完整 WAV，RTF 为该耗时除以音频时长。

| 音频 / 步数 | 基线中位 ms | 候选中位 ms | 耗时降低 | RTF 基线 → 候选 | A1/B1/B2/A2 各启动中位 ms |
|---|---:|---:|---:|---|---|
| 6 s / 8 | 392.4 | 358.7 | 8.6% | 0.0654 → 0.0598 | 322 / 433 / 305 / 491 |
| 6 s / 50 | 1781.7 | 1771.6 | 0.6% | 0.2969 → 0.2953 | 1794 / 1641 / 1843 / 1771 |
| 30 s / 50 | 1800.4 | 1681.9 | 6.6% | 0.0600 → 0.0561 | 1800 / 2184 / 1676 / 2029 |

三组的两对独立启动比较均有一次反向。当前采样不足以确认可重复的 HTTP 收益。每个场景的全部 20 份 WAV 均逐字节一致（包含预热），且均为指定长度、双声道、44.1 kHz。[逐请求记录](requests.json)

单独加载真实权重、预热后，采集 6 秒 / 8 步生成中第一次完整 ContinuousTransformer 前向，基线的 aten::cos 与 aten::sin 各 48 次，候选各 1 次。时间线可下载后使用 Perfetto 打开。[基线 trace](dit-baseline.json.gz) · [候选 trace](dit-candidate.json.gz)

Stable Audio 3 pipeline 与 sampling 两个测试文件共 16 项通过。新增用例覆盖同长度改变频率、变长度、memory token、跨层复用、梯度反传、differential attention 和等长 cross-attention（含独立 K 频率）。

### 复现

在实验机将此目录放入 ~/omni-pr-eval/sa3-rope-final。使用上述两个 git 提交分别导出 vllm_omni/diffusion/models/stable_audio_3/stable_audio_3_transformer.py，命名为 baseline.py 和 candidate.py。将候选提交的 tests/diffusion/models/stable_audio_3 目录复制为此目录的 tests。服务和依赖挂载位置见 serve.sh。按顺序运行以下命令。

```bash
bash serve.sh baseline a1
bash serve.sh candidate b1
bash serve.sh candidate b2
bash serve.sh baseline a2
bash verify.sh
```

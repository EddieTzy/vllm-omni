# PR 前检查经验

贡献检查记录。后续更新或提交 PR 前，按改动涉及的范围核对；不能用这份清单代替当前源码、实机验证或仓库要求。

## 每次提交前逐项核对

本页只从 EddieTzy 自己的上游 PR 提炼历史反馈。2026-12-04 核对 vLLM-Omni #11068、#11119、#11375、#11544，以及 SGLang-Omni #3283、#3408、#4218、#4221、#4715。具体维护者建议主要来自 #11119 和 #11375。LGTM、作者自己的验证和自动提醒单独看待。每次给适用项附上测试名、提交或数据链接；不适用的项目写一句原因。

### 维护者在这些 PR 里实际指出的问题

- [ ] **比较优化前后的错误行为。** 有效输入做数值对照，再故意给一个刚好越界的输入。Higgs 把索引改为相等比较后，非法 EOS 从显式报错变成静默继续。Sy0307 建议把固定配置检查放在初始化，避免每步付费。[原评论](https://github.com/vllm-project/vllm-omni/pull/11119#discussion_r4693303584)
- [ ] **核对快路径实际选中了谁。** 从默认配置走真实调用链，测试快路径和回退的选择及结果。Sy0307 和 linyueqian 都指出 ROCm 也会报告 CUDA 张量属性。若只声明 NVIDIA 优化，应使条件与测试范围一致；若声称支持 AMD，应给出对应证据。[Higgs](https://github.com/vllm-project/vllm-omni/pull/11119#discussion_r4693303601) · [CosyVoice3](https://github.com/vllm-project/vllm-omni/pull/11375#discussion_r4761744030)
- [ ] **有跨步、跨行状态就测真实组件。** linyueqian 建议用两个不同的流经过历史窗口翻转和最后一块，再与逐流执行对照每行长度、波形及相位。选会暴露状态串行、错行或丢失的输入；能被刻意引入的边界错误触发的测试更有辨别力。[HiFT 原评论](https://github.com/vllm-project/vllm-omni/pull/11375#discussion_r4761744039) · [Higgs 的边界突变验证](https://github.com/vllm-project/vllm-omni/pull/11119#issuecomment-7159318438)
- [ ] **用能拆穿假设的负载测收益。** timzsu 指出固定波次会让 HiFT 各请求持续同相位。若收益依赖合批或命中，增加错峰到达的实测，或统计真实负载下能合到多行的调用数。采用与本次收益条件相对应的反例。[原评论](https://github.com/vllm-project/vllm-omni/pull/11375#discussion_r4781263382)
- [ ] **让关键数据流可单测。** timzsu 建议删掉与分组键重复的注释，并考虑把较长的分组、状态拼接与按行回填抽成可单测的函数。Sy0307 还建议 mask kernel 只写需要改变的位置。[注释](https://github.com/vllm-project/vllm-omni/pull/11375#discussion_r4781269491) · [按行回填](https://github.com/vllm-project/vllm-omni/pull/11375#discussion_r4781277740) · [mask 评审](https://github.com/vllm-project/vllm-omni/pull/11119#pullrequestreview-6055542476)
- [ ] **提交前记清最终代码和实测版本，提交后核对完整 CI。** linyueqian 在 CosyVoice3 上指出同一 head 的绿色构建只跑了一个步骤，而较完整的构建仍有失败。打开实际 build 检查测试范围；区分已复现、上游已知和原因待定的失败，记录还需在最终 head 重跑什么。[原评审](https://github.com/vllm-project/vllm-omni/pull/11375#pullrequestreview-6141067120)

### 自己的 PR 收到的机器人提醒

- [ ] **性能证据。** 写明瓶颈、用户指标、硬件、base/head、输入、预热、次数与波动。分开采集 profiler 和正式计时；叠加多个改动时单独对照。记录端到端表现、阶段归因和输出等价性。[#11068 自动提醒](https://github.com/vllm-project/vllm-omni/pull/11068#issuecomment-7125860479)
- [ ] **作者自审。** 开 PR 后按仓库提醒留下简短 self-review，说明自己检查了什么。#11544 的梯度开启、关闭和输出对照来自作者自审，本次查阅时没有找到维护者针对 RoPE 的意见。[自动提醒](https://github.com/vllm-project/vllm-omni/pull/11544#issuecomment-7340083916) · [作者自审](https://github.com/vllm-project/vllm-omni/pull/11544#issuecomment-7340348904)

## Higgs v2 mask：边界、平台和 kernel 读写

来源：[vLLM-Omni #11119 的评审](https://github.com/vllm-project/vllm-omni/pull/11119#pullrequestreview-6055542476)。修正提交：[`b19471884`](https://github.com/EddieTzy/vllm-omni/commit/b19471884f41310fc1429357a5eca95bdcbcb0db)。记录日期：2026-11-25。

### 1. 向量化不能悄悄改变非法输入的行为

旧实现使用 token ID 索引张量，越界会抛错；改成 `v == eos` 等比较后，越界 ID 可能只产生全 false 的比较结果，静默继续，甚至无法正常收尾。

提交前检查：

- 索引改比较、掩码或自定义 kernel 时，同时检查合法输入等价性和非法输入失败方式。
- 配置中固定的边界约束应在配置或初始化时一次性校验，避免放进逐步执行的热路径。
- BOS/EOS 等 ID 至少覆盖负数、等于词表大小、超过词表大小；也测试合法边界及配置序列化往返。
- 本次两种 stream token × `-1/1026/1027` 的 6 个用例在旧配置均未抛错；修正后明确抛 `ValueError`。

### 2. `Tensor.is_cuda` 不等于 NVIDIA

PyTorch ROCm/HIP 张量也可能满足 `.is_cuda`。只看张量属性，会把 AMD 意外送入只在 NVIDIA 上验证的新路径。

提交前检查：

- 同时核对平台、依赖可用性与张量设备；本次使用 `current_platform.is_cuda() and HAS_TRITON and cb_logits.is_cuda`。
- 快路径的平台范围必须和测试的 skip 条件、CI 标记及 PR 支持声明一致。
- 在不支持快路径的平台上保留原实现，并延迟导入平台相关 kernel。
- 分发模拟测试应检查回退后的结果；模拟不能替代 AMD 实机测试。
- ROCm 继续使用原路径与 ROCm 获得新 kernel 加速，是两个不同声明。后者需要 AMD 实机等价性验证；若宣称性能收益，还需对应设备的性能证据。

### 3. 原地掩码只需写被禁止的位置

若允许的 logits 必须原样保留，不必把它们读出再写回。可用写掩码：

```python
tl.store(ptr, -float("inf"), (v < vocab_size) & ~allowed)
```

提交前检查：

- 写掩码同时约束有效地址与需修改的位置，不能只看是否减少代码行数。
- 覆盖 NaN/Inf、FP32/FP16/BF16、不同 delay 状态、strided 张量及 padding 不变、空 batch。
- 减少读写不能直接写成额外端到端加速，收益需要单独测量。

### 4. 评审修改后，证据必须跟随提交版本

- 本次修正后的定点测试为 RTX PRO 6000 上 `38 passed, 1 warning`，本地 pre-commit 检查通过。
- 既有端到端性能和完整音频配对来自上一版；kernel 修改后，应在 PR 中明确哪些已重测、哪些沿用历史结果，不能称新 head 已完成旧版全部验证。
- CI 必须看新 head 的结果，不能沿用旧 head 的绿色状态。
- 在对应 GitHub review thread 中说明修正提交和验证范围，保留给 reviewer 复查；无需再重复回复通知邮件。

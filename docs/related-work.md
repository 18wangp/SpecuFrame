# 相关工作与架构边界

调研截至 2026 年 12 月 21 日。以下按公开论文、实现和产品说明比较机制。未公开的调度细节记为未知。本文没有在统一硬件或任务上对这些项目做性能排名。

## 哪些工作最接近？

| 公开工作 | 和 SpecuFrame 的交集 | 具体差异 |
|---|---|---|
| [Chronotope](https://arxiv.org/abs/2611.31522)，2026 年 11 月 | 观察到动作生效之间，界面可能已经变化。两者都处理待执行动作的有效性。 | Chronotope 可以保留、更新或重决策。SpecuFrame 的复核器只判断已有候选能否采纳。SF-S2 的 Android 适配器还允许严格受限的上一轮点击参与竞争。 |
| [Eidolon](https://arxiv.org/abs/2612.21689)，2026 年 12 月 | 在等待模型完成推理时提前产生候选，重叠部分工作。 | Eidolon 在隔离的桌面分支提前执行候选，等待策略核验。SF-S1 在一个设备会话上并行推理，复核成功后才向手机发送获胜动作。 |
| [Speculative-GUI-Fork](https://github.com/AAH20/speculative-gui-fork) | 仓库说明中也有分支竞争及胜者选择。 | 该项目描述了多个虚拟显示器分支及合并。SpecuFrame 中的分支是不同观察时刻的推理请求，只有一份真实设备状态。 |
| [Skydive](https://openai.com/index/meet-skydive/)，2026 年 12 月 | 屏幕在执行过程中持续采集，用户可以中途改变指令。 | Skydive 官方介绍实时视频和音频输入，没有说明是否使用相同的多实例调度。SpecuFrame 从帧缓存取出单帧，按配置附加 OCR，逐请求交给模型。 |
| [Staggered Asynchronous Inference](https://arxiv.org/abs/2412.14355) 与[开源实现](https://github.com/CERC-AAI/realtime_rl)，2024 年 12 月预印本 | 错峰发起异步推理，使环境交互频率有机会高于单次推理频率。 | 该工作面向实时强化学习。SF-S2 的发起节奏和设备提交节奏分离，每次提交还取决于当前指令、历史版本、动作类型和最新页面。 |

## 在代码中核对两条路径

- [调度器](../src/specuframe/executor/scheduler.py)按实例状态派发请求，发起时取得观察。SF-S1 在步内错峰，首个合格候选获胜后取消其余请求。SF-S2 只在一条指令开始时做首次错峰，之后各实例独立运行。
- [候选规则](../src/specuframe/candidates.py)检查会话、指令、历史版本和步号。[手机画面复核](../src/specuframe/validation/screen.py)针对不同动作比较屏幕。上一轮返回的候选只在启用复用并满足额外条件时参与竞争，例如明确指令里的唯一文本目标保持稳定。过期的结束或求助申请不得复用。
- [历史管理](../src/specuframe/context.py)负责预填充和压缩换班。[普通审阅](../src/specuframe/helper/board.py)在动作之间发布，和执行器实例数分别配置。两个阶段均支持关闭 Helper。
- [离线实验](../examples/scheduler_matrix.py)覆盖实例数量、执行路径、预填充与压缩的组合。它检验动作顺序和运行时行为，真实性能仍需同设备、同任务和同模型对照。

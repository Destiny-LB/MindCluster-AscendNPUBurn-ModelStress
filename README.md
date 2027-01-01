# MindCluster-AscendNPUBurn-ModelStress · fault-lab

这里交付需要在**真实故障卡**上验证的实验、配套对照和离线分析工具。开发机准备代码，目标机 Agent 执行指定任务，原始数据留在目标机。反馈时打开单文件 HTML，拍摄总览和需要讨论的异常页即可。

[GitHub 主仓](https://github.com/Destiny-LB/MindCluster-AscendNPUBurn-ModelStress) · [GitCode 镜像](https://gitcode.com/qq_18720559/MindCluster-AscendNPUBurn-ModelStress) · [目标机 Agent 通用任务单](AGENTS.md)

## 选择实验

没有默认实验或卡号。先读通用任务单，再读对应行的任务单。编号沿用既有实验记录，未编号的对照沿用原名。E013 至 E016 在独立导出目录运行，其余任务的模块位于 `sdc_lab/`。

| 任务单 | 要验证的问题 | 执行入口 | 离线分析 |
|---|---|---|---|
| [E016](experiments/E016/AGENTS.md) | Dense、Qwen、DS 同值工作集轮换，108 组完整 Block 和 12 组连续计算对照。每卡 120 组 × 30 秒，有效测量 60 分钟 | 独立导出目录内的 `experiment.py` | `report.py`，单页总览，明细折叠 |
| [E015](experiments/E015/AGENTS.md) | 9 套完整 Block 分别固定数据、换输入与梯度、联合换权重，另有 3 组连续计算对照。每卡有效测量约 15 分钟 | 独立导出目录内的 `experiment.py` | `report.py`，三路对照和逐套命中 |
| [E014](experiments/E014/AGENTS.md) | 连续计算精度与输入分布对照，7 组原配置和 23 组新增配置，每卡有效测量 15 分钟 | 独立导出目录内的 `experiment.py` | `report.py`，多卡分组及首错报告 |
| [E013](experiments/E013/AGENTS.md) | 950 增量筛查及四路径窗口扫描，每卡有效测量 15 分钟 | 独立导出目录内的 `experiment.py` | `report.py`，多卡拍照报告 |
| [E012](experiments/E012/AGENTS.md) | 主乘法规模、连续时间和间隔如何影响检出 | `scale` | `scale_analysis`，受托补测用 `scale_match` |
| [E011](experiments/E011/AGENTS.md) | 前向调度的效果能否跨五类计算路径复现 | `transfer` | `transfer_analysis` |
| [E009](experiments/E009/AGENTS.md) | MLA 批长、校验队列和缓冲区复用 | `mla_schedule --case burst` | `analyze.py --burst` |
| [E008](experiments/E008/AGENTS.md) | 同一投影与前向子图对数值分布是否敏感 | `mla_schedule --case numeric` | `analyze.py --schedule` / `--schedule-matrix` |
| [E007](experiments/E007/AGENTS.md) | MLA 前向调度与同步位置 | `mla_schedule` | 同上 |
| [E006](experiments/E006/AGENTS.md) | 连续投影、输出复用与校验节奏 | `mla_continuity` | `analyze.py --continuity` |
| [E004](experiments/E004/AGENTS.md) | 从上游 MatMul 到 MLA 子图的检出变化 | `mla_bridge` | `analyze.py --bridge` |
| [E003 / FFN](experiments/E003/AGENTS.md) | MLA 十二组或 FFN 缩放五组 | `main.py --suite mla_coverage` 或 `ffn_scaling` | `analyze.py` |
| [投影对照](experiments/projection/AGENTS.md) | 独立乘法和模型子图的差异 | `main.py --suite projection` 或 `transfer` | 单卡 Report，可选横向复核 |
| [历史 Block 对照](experiments/block/AGENTS.md) | 复测历史模型与已有配置 | `main.py` | [自比较和横向复核](experiments/block/reporting.md) |

E004、E006 需要已有 Ascend NPU-Burn 26.2.0 的 MatMul 环境。其余任务复用目标机的昇腾 PyTorch 容器。投影对照的 `--suite transfer` 和 E011 是两套独立实验。

## 无金标自检

E013 至 E016 均支持单卡或多卡独立自检。无金标时，所有卡（含阳性对照）都用 `--role target`，导出目录的 `report.py` 只传 `--targets` 和 `--out`。保留导出包和完整结果，后续可在同一实验条件下单独补跑金标，再离线比较。

## 拍照反馈

执行机会生成离线 `report.html`。E013 至 E016 默认只展示一张逐卡总览。通常拍这一张就够了。异常时按需展开“异常位置与首错样本”。其余分组、核对明细和参数均默认折叠。左右键切换已展开页面，Home 回到总览。

较早的实验按页展示，先看测量总览，异常时通过页脚跳到对应章节。原始证据留在目标机。

测量异常按步计数。参考异常、跳过和跨卡比较分别判读。零异常仅说明此次窗口未观察到差异。同卡自比较可能漏掉稳定重复的错误。

## 维护范围

- `main` 维护端到端训练压测，`block-stress` 维护 Block 压测与回归。这里保留本分支的历史对照实现，复测时记录实际提交。
- 新增实验时，把[任务单模板](experiments/TEMPLATE.md)复制到 `experiments/<编号>/AGENTS.md`，填写后在上表加一行。沿用现有入口和报告格式时，只需写清本次参数及判读方法。
- 仅在开发机 CPU 或正常卡运行的独立实验留在当地。仓库不收录原始报告、照片、日志和机器凭据。

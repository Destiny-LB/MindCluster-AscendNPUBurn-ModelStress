# MindCluster-AscendNPUBurn-ModelStress-Patch

面向 [Ascend/MindCluster-AscendNPUBurn](https://gitcode.com/Ascend/MindCluster-AscendNPUBurn) 的**模型级压测补丁实验项目**。目标是在现有算子压测之外，利用模型前向、反向和权重梯度的同卡自比较，检测静默数据错误（SDC）。

当前处于独立验证阶段，尚未合入上游。可复用 Ascend NPU-Burn 的容器，直接运行本仓库的 Python 入口，无需修改上游源码或下载预训练权重。待模型用例和检测方法成熟后，再将它们接入上游的用例调度和报告流程。

**代跑 Agent 请先读 [AGENTS.md](AGENTS.md)**。复用已有的 CANN、PyTorch、torch_npu 环境。运行时不需要联网。

## 实验模型

| 模型标识 | 计算路径 | 默认序列长度 | 参考结果 |
|---|---|---|---|
| [simplified_qwen3](sdc_lab/models/simplified_qwen3.py) | BF16 单层 MoE 前向和反向 | 128、512、2048、4096 | 8 个前向、8 个反向及 5 个权重梯度张量 |

单层解码器保留 2048 隐藏维、32 个 Q 头、4 个 KV 头、128 头维和 128 选 8 的专家路由，专家中间维度为 768。使用随机权重、固定输入和固定上游梯度，无优化器。当前只处理单卡瞬时不一致。

## 运行入口

```bash
python3 main.py --list-models
python3 main.py --help
```

上述命令在没有 torch 的主机上也可运行。省略 `--model` 时默认使用 `simplified_qwen3`。在 NPU 容器中确认逻辑设备编号并设定环境变量 D 后，可运行单组冒烟。

```bash
python3 main.py --model simplified_qwen3 --device "${D:?}" --smoke
```

默认按序列长度和种子 2123、2124 轮换。每组先预热，生成同卡参考并检查有限性，连续 5 次一致才进入测量。每步精确比较激活值和中间梯度，权重梯度按 INT64 位模式全量比较。发现差异后记录现场并复算 3 次。重复、稳定的错误可能污染参考，非确定性也可能产生差异。单次结果不能判定硬件是否健康。

## 结果与状态

默认报告写入 `results/<模型名>_npu<逻辑编号>_<UTC时间>/`。每次运行产生一个目录。`summary.json` 记录模型、参数、运行状态及异常迭代数，`events.jsonl` 记录进度和异常，运行时异常另存 `error.log`。实验产物留在本地。

| 退出码 | 状态 | 说明 |
|---|---|---|
| 0 | ENV_OK / PASS | 环境入口可用 / 测试窗口内未观测到差异 |
| 1 | RUNTIME_ERROR | 检查异常堆栈和依赖 |
| 2 | MISMATCH | 正式比较出现差异。参数解析错误也可能退出 2，请核对报告 |
| 3 | UNSTABLE_REFERENCE | 参考不稳定或出现非有限值 |
| 130 | INTERRUPTED | 用户中断 |

## 增加模型

1. 在 [sdc_lab/models](sdc_lab/models) 新增模块。声明支持的 `LENGTHS`、`SMOKE_LENGTH`、有序且唯一的检查点名称 `KEYS` 和其中需按位比较的 `DW`。
2. 模块实现 `setup(index)`，延迟加载 NPU 依赖，返回含 `missing_ops` 的环境信息。实现 `Model(tokens, seed).run()`，返回以检查点名称为键的 BF16 张量字典。参考与每轮结果必须保持独立。打包比较要求权重梯度最后一维能被 4 整除。
3. 在 [模型注册表](sdc_lab/models/__init__.py) 注册。优先复用 [调度](sdc_lab/runner.py)、[比较](sdc_lab/compare.py) 和 [报告](sdc_lab/report.py)，避免将模型特有的算子加入通用入口。
4. 执行 `python3 -m unittest discover -s tests -v` 验证通用逻辑，再在目标硬件验证实际算子、确定性、故障定位和显存需求。

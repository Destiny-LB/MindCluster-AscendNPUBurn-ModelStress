# MindCluster-AscendNPUBurn-ModelStress

本分支 `block-stress` 用于单层 Transformer Block 压测与历史故障回归。

面向昇腾 NPU 的模型级静默数据损坏（SDC）压测工具。通过重复执行 Transformer 模型的前向和反向传播，检查相同输入下的激活值、中间梯度和权重梯度是否一致。

- **单卡自比较**用于初筛。每张卡独立建立参考，逐步检查计算结果，记录出现差异的用例和检查点。
- **离线横向比较**用于复核。自比较通过后，用已知正常卡的报告作为基准，检查目标卡在相同输入下的参考结果是否与基准一致。

项目可独立、离线运行，无需安装 Ascend NPU-Burn 或下载预训练权重。

## 快速开始

在已配置 CANN、PyTorch、torch_npu 和 NumPy 的昇腾环境中，进入项目根目录。每次调用只使用一张 NPU。下面假设目标卡在当前环境中的**逻辑编号**为 `0`，请按实际映射修改 `D`。`--label` 只给报告添加标签。

```bash
D=0
python3 main.py --model all --suite coverage --device "$D" --check-env
```

环境检查返回 `ENV_OK` 后，先对同一套用例做冒烟测试。每组测量 3 步，完整跑完应为 88 组、264 步。

```bash
python3 main.py --model all --suite coverage --device "$D" --smoke
```

冒烟通过后，去掉 `--smoke` 运行完整压测。默认有效测量时间约 44 分钟。终端的 `Report` 行会打印本次报告目录。

```bash
python3 main.py --model all --suite coverage --device "$D"
```

只想先验证一组前反向计算时，可以运行 `python3 main.py --model simplified_qwen3 --device "$D" --smoke`。

## 选择模型和用例集

三个模型均为单层 BF16 模型，批量大小为 1。每组用例按种子生成权重、输入和上游梯度，组内保持不变，不更新权重。

| 模型 | 主要计算路径 | 前向检查点 | 中间梯度 | 权重梯度 |
|---|---|---:|---:|---:|
| [simplified_dense](sdc_lab/models/simplified_dense.py) | 多头注意力、全连接 SwiGLU、普通矩阵乘 | 10 | 14 | 4 |
| [simplified_qwen3](sdc_lab/models/simplified_qwen3.py) | 分组查询注意力、MoE 路由、分组矩阵乘 | 10 | 13 | 5 |
| [simplified_ds3](sdc_lab/models/simplified_ds3.py) | 多头潜在注意力（MLA）、分组路由、共享专家和路由专家 | 16 | 20 | 10 |

三个模型在两处 RMSNorm 反向传播中，都检查精度转换前的 FP32 分支梯度（`d_norm1_input_fp32`、`d_norm2_input_fp32`）和转换后、残差相加前的 BF16 分支梯度（`d_norm1_input`、`d_norm2_input`）。这些位置可以分别观察舍入或残差相加可能掩盖的差异。

`d_silu` 记录 SiLU 输出收到的 BF16 梯度，即门控乘法反传后、乘以 SiLU 导数前的梯度。Dense 检查全连接分支，两个 MoE 检查路由专家，DS3 还用 `d_shared_silu` 单独检查共享专家。新增梯度会增加参考存储和逐步比较开销。

Dense 和 Qwen3 另检查旋转后的 `Q_rope`，DS3 的 `Q` 已包含旋转分量。两个 MoE 模型在专家筛选前检查全部 FP32 `router_scores`，Qwen3 取 Softmax 输出，DS3 取加偏置前的 Sigmoid 输出。其余检查点使用 BF16。

`--model` 可选一个或多个模型，省略时默认使用 `simplified_qwen3`。指定 `all` 时，程序在同一张卡上交替执行各模型的用例。

[预设用例集](cases/) 默认每组测量 30 秒，按计划执行一遍。下表按全部模型计算，时长不含初始化、建立参考、异常取证和组尾等待。

| `--suite` | 适用场景 | Dense | Qwen3 | DS3 | 合计 | 有效测量时间 |
|---|---|---:|---:|---:|---:|---:|
| `regression` | 复测曾出现差异的参数组合 | 1 | 3 | 2 | 6 组 | 3 分钟 |
| `baseline` | 对照 4 种序列长度和 2 个种子的组合 | 8 | 8 | 8 | 24 组 | 12 分钟 |
| `coverage` | 测试 Dense 的长度和宽度边界，覆盖 MoE 的长度、种子、专家数、TopK 和专家宽度组合 | 16 | 36 | 36 | 88 组 | 44 分钟 |
| `rotation` 单轮 | 分轮巡检，每轮覆盖 MoE 五个参数的两两组合 | 13 | 22 | 22 | 57 组 | 28 分 30 秒 |
| `rotation` 全三轮 | 扩展配置范围，包含完整的 `coverage` 用例集 | 39 | 66 | 66 | 171 组 | 85 分 30 秒 |

使用 `--round 1`、`--round 2` 或 `--round 3` 选择单轮，省略时依次执行三轮。`--list-cases` 可以在没有 NPU 的环境中预览执行顺序和完整参数。

```bash
python3 main.py --model all --suite rotation --round 1 --list-cases
python3 main.py --model all --suite rotation --round 1 --device "$D"
```

要调整每组时长，使用 `--case-duration`，单位为秒。`--duration` 限制所有模型共享的有效测量总秒数，可能截断或重复计划。需要完整执行一遍预设用例集时，省略 `--duration`。

### 历史异常回归

`block-stress` 从重构前的 `135af74` 分出。保留原来的随机上游梯度、权重生成顺序、路由与矩阵尺寸。`regression` 从现有用例中抽取六组，按 Dense、Qwen3、DS3 交替执行。前三组分别使用长度和种子 (128, 2123)、(512, 2123)、(2048, 2124)。后续三组补充另外的 MoE 配置。完整参数可在本机预览。

```bash
python3 main.py --model all --suite regression --list-cases
```

与快速开始使用相同的环境检查、冒烟和正式测量流程，将 `--suite coverage` 换为 `--suite regression`。全模型冒烟共 18 步。正式测量如需每组 60 秒，追加 `--case-duration 60`，一遍共 6 分钟。保留每组实际步数、异常步数与检查点组合。单次未复现不代表故障消失。此集合用于回归，全面筛查仍用 `coverage`。

对照新增检查点的影响时，可使用提交 `05c33f3`。它包含相同的回归清单和原有检查点。保持设备、环境、参数和时长一致，分别统计每组的测量步数、异常步数及命中位置。跨提交请分别判读报告，`--compare` 仅用于同一模型源码下的横向比较。

### 复测指定配置

从异常报告中取出模型名、序列长度、种子和模型参数，省略 `--suite` 即可单独复测。下例对一个 Qwen3 配置测量 60 秒。

```bash
python3 main.py --model simplified_qwen3 --device "$D" \
    --seq-length 512 --seed 2123 --experts 128 --topk 8 --expert-width 768 \
    --duration 60 --case-duration 60
```

手动指定参数时，默认总时长为 3600 秒，每组 60 秒。每个参数可以传入多个值，程序会生成所有组合。手动参数不能与 `--suite` 混用。

| 参数 | 适用模型 | 可选值 |
|---|---|---|
| `--seq-length` | 全部 | 128、512、2048、4096，Dense 另支持 127、129、511、513、2047、2049 |
| `--seed` | 全部 | 0 到 2⁶³−1，常规压测默认使用 2123 和 2124 |
| `--ffn-width` | Dense | 6142 至 6146 |
| `--experts` | Qwen3、DS3 | 64、128、256 |
| `--topk` | Qwen3、DS3 | 2、4、8 |
| `--expert-width` | Qwen3、DS3 | Qwen3 为 766 至 770，DS3 为 510 至 514，仅调整路由专家 |

## 自比较如何判定异常

1. **建立参考。** 每组预热一次，再独立计算两次。所有检查点的值均有限且两次结果一致时，采用第一份结果。否则记一次参考异常，并计算第三次。若能找到两份完全一致且数值有限的结果，就采用其中一份作为参考。
2. **逐步比较。** 每步全量检查激活值、中间梯度和权重梯度。激活值和中间梯度精确比较，权重梯度按位比较。每组首次测量异常记录详细差异，后续异常继续统计，不追加复算。
3. **继续或停止。** 无法建立参考的用例会被跳过。默认继续执行后续用例，指定 `--stop-on-error` 可在首次参考异常完成判定或首次测量异常完成取证后停止。

### 读取单卡报告

默认报告保存在 `results/` 下，每次运行单独建目录。先看 `summary.json` 的 `status` 和分模型统计 `by_model`，再查 `events.jsonl` 中对应的用例。

| 状态 | 退出码 | 含义 |
|---|---:|---|
| `ENV_OK` | 0 | 环境检查通过，尚未测量 |
| `PASS` | 0 | 本次测量窗口内未发现不一致 |
| `MISMATCH` | 2 | 参考建立时出现异常并恢复，或测量时发现差异 |
| `UNSTABLE_REFERENCE` | 3 | 至少一组无法建立有效参考 |
| `RUNTIME_ERROR` | 1 | 运行失败，查看 `error.log` |
| `INTERRUPTED` | 130 | 运行被中断 |

- **完成情况**可对照 `plan.json` 和 `summary.json` 中的计划组数 `planned_cases`、完成组数 `cases`、跳过组数 `skipped_cases`。跳过的用例没有测量结果。
- **异常率**按 `errors / steps` 计算。`errors` 是测量异常步数，同一步命中多个检查点只计一次。`total_errors` 还包含建立参考时的异常次数 `reference_errors`。
- **异常位置**可查 `DETAIL` 中的检查点、首个差异坐标、数据类型、期望值、实际值和异或值（BF16 为 4 位十六进制，FP32 为 8 位）。`CASE_DONE` 给出该组的异常步数、最长连续异常步数及检查点组合。每组只记录首次测量异常的 `MISMATCH` 事件，不能用事件条数代替异常步数。

## 离线横向比较

同一张卡如果每次都算出相同的错误结果，自比较可能通过。可以在相同环境下用相同的用例集分别压测基准卡和目标卡，再比较两次运行保存的输入和参考结果。比较过程只需要 Python 标准库，不占用 NPU。

将 `REF` 和 `TARGET` 分别设为已知正常卡和目标卡的**单次报告目录**。每个目录都要包含 `summary.json`、`plan.json` 和 `digests.jsonl`。`--target` 后可传多个目录。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${TARGET:?}" --output results
```

- 双方必须独立完成自比较并得到 `PASS`，至少跑完一遍完整计划。默认保存每组输入、权重和参考检查点的 SHA-256 摘要。使用 `--no-digest` 或仅执行 `--check-env` 的报告无法比较。
- 设备型号、架构、Python、PyTorch、torch_npu、CANN、驱动版本和模型源码必须一致。用例集、模型、轮次、全部参数和各配置执行次数也必须一致。允许执行顺序、设备编号、时长和步数不同。
- 容器内需能读取宿主机驱动的 `version.info`。默认目录为 `/usr/local/Ascend/driver`，也可通过 `ASCEND_DRIVER_HOME` 指定。缺失时横向比较会返回 `INCONCLUSIVE`。检查点变更后请用同一份模型代码重新采集两侧报告。
- 每组先比较输入和权重，只有一致时才比较参考输出。摘要可定位到具体张量，无法还原差异元素的坐标。

比较结果单独写入 `results/compare_<UTC时间>/summary.json`。查看 `targets` 中每张目标卡的状态及 `cases` 中的差异键 `keys`。

| 状态 | 退出码 | 含义 |
|---|---:|---|
| `PASS` | 0 | 全部用例的输入和参考输出均一致 |
| `INPUT_MISMATCH` | 2 | 输入或权重不同，该组跳过输出判定 |
| `MISMATCH` | 2 | 输入相同，参考输出存在差异 |
| `INCOMPATIBLE` | 3 | 环境、用例计划或重复次数不同，不做部分比较 |
| `INCONCLUSIVE` | 3 | 自比较未通过、用例未跑全或报告缺少必要信息 |

两张卡产生相同的稳定错误时，两种检查都可能通过。观察到差异时，应结合运行环境和复测结果判断原因，单次差异无法直接定位到具体硬件单元。

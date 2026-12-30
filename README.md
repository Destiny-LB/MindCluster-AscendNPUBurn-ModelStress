# MindCluster-AscendNPUBurn-ModelStress

在昇腾 NPU 投入训练前，通过可重复的语言模型前反向计算筛查静默数据损坏（SDC）。每个进程只用一张卡，独立建立参考并逐步比对。可在 CPU 上用指定的正常卡报告做离线复核。无需训练数据集、预训练权重或 Ascend NPU-Burn。

## 快速开始

用 Python 标准库预览模型和计划，不加载 PyTorch，也不访问设备。

```bash
python3 main.py --list-models
python3 main.py --workload block --list-models
python3 main.py --model all --smoke --list-cases
python3 main.py --model all --list-cases
```

在已经配置 CANN、PyTorch、torch_npu 和 NumPy 的环境中，确认容器内的**逻辑卡号**并设置 `D`。先检查环境，再冒烟。确认两步分别返回 `ENV_OK` 和 `PASS`，且没有跳过用例后，再执行正式压测。

```bash
python3 main.py --device "${D:?}" --model dense --check-env
python3 main.py --device "${D:?}" --model dense --smoke
python3 main.py --device "${D:?}" --model dense --case-duration 30
```

`--label` 只给报告添加标签，不选卡。`--check-env` 检查设备和所需的 torch_npu 接口。各算子形状、反向支持和确定性需要在目标环境冒烟验证。当前版本三种端到端模型均有 CPU 小图测试，尚未在目标 NPU 上整体复验。执行不支持的算子时保留错误，不自动回退到 CPU。

## 综合压测（默认）

`--workload comprehensive` 采用固定权重的端到端前反向。每组按种子生成 T+1 个 Token，前 T 个作输入，后 T 个作标签。强制第一个和第三个 Token 相同，让查表反向包含重复索引的梯度加和。

```text
Token IDs → Embedding → Transformer Block → Final RMSNorm → LM Head
         → 下一词交叉熵 → 反向求全部权重梯度 → 逐步校验
```

Embedding 和 LM Head 使用独立权重。组内固定输入及权重，复用参考。训练张量使用 BF16，损失用 FP32。每步通过实际损失产生梯度，不做跨批梯度累积、AdamW 更新、推理或卡间通信。

| `--model` | 计算路径 | 检查点 |
|---|---|---:|
| `dense`（默认） | 1 层门控 GQA，16 个 Q 头、4 个 KV 头，头维 256，部分 RoPE 64 维，Dense SwiGLU | 36 |
| `mla_moe` | 1 层 MLA，低秩投影与展开、分组路由、专家重排、分组矩阵乘和共享专家 | 53 |
| `hybrid_moe` | 2 层串联，先分块线性注意力，再动态稀疏注意力。各层有独立的路由专家和共享专家 | 90 |

三种模型均采用隐藏维度 2,048、词表 32,768。检查项覆盖关键激活、分支梯度、所有权重梯度、标量 Loss 和词表投影等。配置和检查点数用于起步验证，尚未据此确定筛卡时长或检出率。

**Hybrid 的实现范围。** 线性层使用 ELU+1 正值特征、块内因果计算和跨块 FP32 累积的 KV 与 K 状态。稀疏层将序列按 64 个 Token 分块，每块首个查询按内容选择至多两个已完成的历史块，按索引读取 KV，与当前块的因果位置联合归一化。选择索引由各头共享。反向通过选中的 KV，离散选择不求导。`sparse.selected` 中的 -1 表示历史不足。这是两种计算路径的简化实现，未使用专用线性或稀疏融合算子。

### 配置与预算

| 参数 | 适用范围 | 默认值与可选值 |
|---|---|---|
| `--seq-length` | 三个模型 | 默认 2048，可选 512、1024、2048、4096 |
| `--seed` | 三个模型 | 默认 35017、35041，可选 0 到 2⁶³−1 |
| `--ffn-width` | dense | 默认 6144，可选 4096、6144、8192 |
| `--experts` | 两个 MoE | 默认 64，可选 32、64 |
| `--topk` | 两个 MoE | 每个 Token 默认选 4 个路由专家，可选 2、4、8 |
| `--expert-width` | 两个 MoE | 每个路由专家及共享专家默认宽 512，可选 512、1024 |

- `--smoke` 默认每个模型用长度 512 和种子 35003 测量 3 步。手动指定长度、种子或其他参数时，对所选组合逐组测量 3 步。可加 `--list-cases` 只预览。
- 正式压测默认按计划执行一遍，每组有效测量 60 秒。`--model all` 在同一卡上交替执行三个模型，默认 6 组，合计约 6 分钟有效测量。可用 `--case-duration` 改每组时长。
- `--duration` 设置共享的有效测量总秒数，可能截短末组或重复计划。未测齐一轮时，综合压测即使已测部分没有差异，也返回 `PARTIAL`。实际墙钟时间另计初始化、建参考、等待摘要等。
- 多模型可显式写成 `--model mla_moe hybrid_moe`。参数必须适用于每个所选模型，不能混用两种工作负载。自定义多个长度、种子等参数时组合执行。

## 兼容原有 Block 回放

`--workload block` 使用固定输入和上游梯度。显式指定 `simplified_*` 或旧版 `--suite` 时自动选择该模式。此时 `--model all` 只展开下表的三个旧模型，省略模型名时仍选 `simplified_qwen3`。原先依赖无参数默认值的脚本请显式加 `--workload block`。

| 模型 | 主要计算路径 | 前向检查点 | 中间梯度 | 权重梯度 |
|---|---|---:|---:|---:|
| [simplified_dense](sdc_lab/models/simplified_dense.py) | 多头注意力、全连接 SwiGLU、普通矩阵乘 | 10 | 12 | 4 |
| [simplified_qwen3](sdc_lab/models/simplified_qwen3.py) | 分组查询注意力、MoE 路由、分组矩阵乘 | 10 | 11 | 5 |
| [simplified_ds3](sdc_lab/models/simplified_ds3.py) | 多头潜在注意力（MLA）、分组路由、共享专家和路由专家 | 16 | 17 | 10 |

三个模型都检查第一处 RMSNorm 反向传播的两个位置。先采集转换前的 FP32 输入梯度 `d_norm1_input_fp32`，再采集转换后、残差相加前的 BF16 分支梯度 `d_norm1_input`。前者能发现转换时被舍入掩盖的差异，后者能发现转换后出现且在残差相加时消失的差异。原有 `d_norm1` 记录归一化输出的梯度，`dx` 记录合并后的输入梯度。第二处 RMSNorm 的 `d_norm2_input` 也在残差相加前采集。

Dense 和 Qwen3 另检查旋转后的 `Q_rope`，DS3 的 `Q` 已包含旋转分量。两个 MoE 模型在专家筛选前检查全部 FP32 `router_scores`，Qwen3 取 Softmax 输出，DS3 取加偏置前的 Sigmoid 输出。其余检查点使用 BF16。

[预设用例集](cases/) 默认每组测量 30 秒，按计划执行一遍。下表按全部模型计算，时长不含初始化、建立参考、异常取证和组尾等待。

| `--suite` | 适用场景 | Dense | Qwen3 | DS3 | 合计 | 有效测量时间 |
|---|---|---:|---:|---:|---:|---:|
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

### 复测旧版配置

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

## 自比较如何判定异常（两种模式共用）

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
| `PARTIAL` | 3 | 综合压测的总预算耗尽，未测完首轮计划 |
| `UNSTABLE_REFERENCE` | 3 | 至少一组无法建立有效参考 |
| `RUNTIME_ERROR` | 1 | 运行失败，查看 `error.log` |
| `INTERRUPTED` | 130 | 运行被中断 |

- **完成情况**可对照 `plan.json` 和 `summary.json` 中的计划组数 `planned_cases`、完成组数 `cases`、跳过组数 `skipped_cases`。跳过的用例没有测量结果。
- **异常率**按 `errors / steps` 计算。`errors` 是测量异常步数，同一步命中多个检查点只计一次。`total_errors` 还包含建立参考时的异常次数 `reference_errors`。
- **异常位置**可查 `DETAIL` 中的检查点、首个差异坐标、数据类型、期望值、实际值和异或值（BF16 为 4 位十六进制，FP32 为 8 位）。`CASE_DONE` 给出该组的异常步数、最长连续异常步数及检查点组合。每组只记录首次测量异常的 `MISMATCH` 事件，不能用事件条数代替异常步数。

综合压测报告在 `summary.json` 的 `args.training` 中记录模型结构和 FP32 检查点。`wall_s` 是本次执行的实际耗时，`measured_s` 是有效测量时间。`READY` 记录参数量、参考字节数、参考损失和初始化至建立参考的时间。`CASE_DONE` 给出每秒 Token 和完整 Block 前反向次数。`MISMATCH` 记录首次测量差异出现时的组内及累积测量时间。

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

## 开发验证

```bash
python3 -B -m unittest discover -s tests
```

纯标准库可验证命令行、计划和报告规则。安装 CPU PyTorch 和 NumPy 后可验证三类小图、梯度、稀疏选块、因果关系和摘要往返。CPU 测试使用测试目录内的算子替身。仅在已确认的空闲 NPU 上显式指定 `TRAINING_TEST_DEVICE` 才会运行新增的设备测试。

当前范围是模型综合压测。计算、数据及调度强化留作后续独立验证。

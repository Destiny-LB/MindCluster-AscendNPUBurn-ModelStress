# MindCluster-AscendNPUBurn-ModelStress

在昇腾 NPU 投入训练前，通过可重复的语言模型前反向计算筛查静默数据损坏（SDC）。每个进程只用一张卡，独立建立参考并逐步比对。可在 CPU 上用指定的正常卡报告做离线复核。无需训练数据集、预训练权重或 Ascend NPU-Burn。

## 快速开始

用 Python 标准库预览模型和计划，不加载 PyTorch，也不访问设备。

```bash
python3 main.py --list-models
python3 main.py --model all --smoke --list-cases
python3 main.py --model all --list-cases
python3 main.py --model all --scope full core --list-cases
```

在已经配置 CANN、PyTorch、torch_npu 和 NumPy 的环境中，确认容器内的**逻辑卡号**并设置 `D`。先检查环境，再冒烟。确认两步分别返回 `ENV_OK` 和 `PASS`，且没有跳过用例后，再执行正式压测。

```bash
python3 main.py --device "${D:?}" --model dense --check-env
python3 main.py --device "${D:?}" --model dense --smoke
python3 main.py --device "${D:?}" --model dense --case-duration 30
```

`--label` 只给报告添加标签，不选卡。`--check-env` 检查设备和所需的 torch_npu 接口。各算子形状、反向支持和确定性需要按所选范围在目标环境冒烟验证。三种模型的两种计算范围均有 CPU 小图测试。执行不支持的算子时保留错误，不自动回退到 CPU。

## 模型综合压测

三个模型共用同一套执行、建参考和逐步校验流程。`--scope` 选择计算范围，默认 `full`。指定 `--scope full core` 时，每组模型参数依次执行两种范围，各自建立参考。相同模型、层数、长度、种子和结构参数使用相同的 Transformer 权重和路由偏置。

```text
full   Token IDs → Embedding → Transformer × N → Final RMSNorm → LM Head
       → 下一词交叉熵 → 反向求全部权重梯度 → 逐步校验

core   激活 X → Transformer × N → 输出 Y
       → 从指定的 dY 反向求 dX 和全部层内权重梯度 → 逐步校验
```

- **完整模型**按种子生成 T+1 个 Token，前 T 个作输入，后 T 个作标签。强制第一个和第三个 Token 相同，让查表反向包含重复索引的梯度加和。Embedding 和 LM Head 使用独立权重，损失以 FP32 计算。
- **核心层**直接在最后一层输出上用 dY 做反向传播。省去嵌入、末层归一化、词表投影和交叉熵。X 和 dY 各自固定，默认独立生成，也可直接提供。联合运行时核心层不会自动使用完整模型的激活和梯度。
- 两种范围均使用 BF16 训练张量，固定组内输入和权重，复用参考，不做跨批梯度累积、AdamW 更新、推理或卡间通信。

| `--model` | 默认计算路径 | full 检查点 | core 检查点 |
|---|---|---:|---:|
| `dense`（默认） | 1 层门控 GQA，16 个 Q 头、4 个 KV 头，头维 256，部分 RoPE 64 维，Dense SwiGLU | 36 | 27 |
| `mla_moe` | 1 层 MLA，低秩投影与展开、分组路由、专家重排、分组矩阵乘和共享专家 | 53 | 44 |
| `hybrid_moe` | 2 层串联，先分块线性注意力，再动态稀疏注意力。各层有独立的路由专家和共享专家 | 90 | 81 |

三种模型均采用隐藏维度 2,048，完整模型的词表为 32,768。两种范围均检查关键激活、分支梯度、输入梯度及参与计算的全部权重梯度。配置和检查点数用于起步验证，尚未据此确定筛卡时长或检出率。

**Hybrid 的实现范围。** 线性层使用 ELU+1 正值特征、块内因果计算和跨块 FP32 累积的 KV 与 K 状态。稀疏层将序列按 64 个 Token 分块，每块首个查询按内容选择至多两个已完成的历史块，按索引读取 KV，与当前块的因果位置联合归一化。选择索引由各头共享。反向通过选中的 KV，离散选择不求导。`sparse.selected` 中的 -1 表示历史不足。这是两种计算路径的简化实现，未使用专用线性或稀疏融合算子。

### 配置与预算

| 参数 | 适用范围 | 默认值与可选值 |
|---|---|---|
| `--scope` | 三个模型 | 默认 full，可选 core 或按顺序给出两者 |
| `--layers` | 三个模型 | 总层数，默认按上表。Dense 和 MLA-MoE 取正整数，Hybrid-MoE 按线性、稀疏交替，取正偶数 |
| `--seq-length` | 三个模型 | 默认 2048，可选 512、1024、2048、4096 |
| `--seed` | 三个模型 | 默认 35017、35041，可选 0 到 2⁶³−1 |
| `--ffn-width` | dense | 默认 6144，可选 4096、6144、8192 |
| `--experts` | 两个 MoE | 默认 64，可选 32、64 |
| `--topk` | 两个 MoE | 每个 Token 默认选 4 个路由专家，可选 2、4、8 |
| `--expert-width` | 两个 MoE | 每个路由专家及共享专家默认宽 512，可选 512、1024 |

- `--smoke` 默认每个模型用长度 512 和种子 35003 测量 3 步。手动指定长度、种子或其他参数时，对所选组合逐组测量 3 步。可加 `--list-cases` 只预览。
- 正式压测默认按计划执行一遍，每组有效测量 60 秒。`--model all` 单范围默认 6 组，合计约 6 分钟有效测量。加上 `--scope full core` 后为 12 组，约 12 分钟。可用 `--case-duration` 改每组时长。
- `--duration` 设置共享的有效测量总秒数，可能截短末组或重复计划。未测齐一轮时，综合压测即使已测部分没有差异，也返回 `PARTIAL`。实际墙钟时间另计初始化、建参考、等待摘要等。
- 多模型可显式写成 `--model mla_moe hybrid_moe`。参数必须适用于每个所选模型。自定义多个长度、种子等参数时组合执行。

### 控制核心层的 X 与 dY

默认分别使用独立 CPU 随机数生成器生成标准正态张量，再转换为 BF16。种子默认为用例 seed 分别与 1、2 按位异或。`--x-seed` 和 `--dy-seed` 可以分别固定其中一项，取值范围与 `--seed` 相同。

也可用 `--x-file` 或 `--dy-file` 提供形状严格为 `[T, 2048]` 的单个浮点 NumPy 数组（.npy，float16/32/64）。同一项的文件和种子互斥。每份文件在本次调用的全部 core 组中共用，只能指定一种序列长度。文件在运行前读取，转换为 BF16 后必须全部有限。冒烟时如使用正式文件，需显式传入相同的 `--seq-length`。计划中对应的种子为 null，横向比较按实际输入摘要核对。

以下命令均只预览计划，不加载外部文件。复测时按 `plan.json` 还原范围、层数、长度、种子和模型参数，文件输入需另行保留。

```bash
python3 main.py --model mla_moe --seq-length 2048 --seed 35017 \
    --experts 64 --topk 4 --expert-width 512 --list-cases
python3 main.py --model all --scope full core --layers 4 --x-seed 11 --dy-seed 23 --list-cases
python3 main.py --model dense --scope core --seq-length 512 --x-file x.npy --dy-file dy.npy --list-cases
```

## 自比较如何判定异常

1. **建立参考。** 每组预热一次，再独立计算两次。所有检查点的值均有限且两次结果一致时，采用第一份结果。否则记一次参考异常，并计算第三次。若能找到两份完全一致且数值有限的结果，就采用其中一份作为参考。
2. **逐步比较。** 每步全量检查激活值、中间梯度和权重梯度。激活值和中间梯度精确比较，权重梯度按位比较。每组首次测量异常记录详细差异，后续异常继续统计，不追加复算。
3. **继续或停止。** 无法建立参考的用例会被跳过。默认继续执行后续用例，指定 `--stop-on-error` 可在首次参考异常完成判定或首次测量异常完成取证后停止。

每层在第一处 RMSNorm 反向过程中检查 FP32 输入梯度 `d_norm1_input_fp32` 和转换为 BF16 后、残差相加前的 `d_norm1_input`。第二处 RMSNorm 同样检查相加前的分支梯度 `d_norm2_input`。两个 MoE 模型还检查专家筛选前的 FP32 路由分数 `router_scores`。Hybrid-MoE 以 `linear.` 和 `sparse.` 区分两层的激活和分支梯度。

### 读取单卡报告

默认报告保存在 `results/` 下，每次运行单独建目录。先看 `summary.json` 的 `status`、分模型统计 `by_model` 和分范围统计 `by_scope`，再查 `events.jsonl` 中对应的用例。`checkpoints` 和 `args.training` 均按模型名、计算范围两级索引，例如 `checkpoints.dense.core`。多次重复基本层结构时，层内张量带有从 1 开始的层号。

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

综合压测报告在 `summary.json` 的 `args.training` 中记录模型结构和 FP32 检查点。`wall_s` 是本次执行的实际耗时，`measured_s` 是有效测量时间。`READY` 记录参数量、参考字节数和初始化至建立参考的时间，仅 full 记录参考损失。`CASE_DONE` 给出每秒 Token 和完整 Block 前反向次数。`MISMATCH` 记录首次测量差异出现时的组内及累积测量时间。

## 离线横向比较

同一张卡如果每次都算出相同的错误结果，自比较可能通过。可以在相同环境下用相同的参数组合分别压测基准卡和目标卡，再比较两次运行保存的输入和参考结果。比较过程只需要 Python 标准库，不占用 NPU。

将 `REF` 和 `TARGET` 分别设为已知正常卡和目标卡的**单次报告目录**。每个目录都要包含 `summary.json`、`plan.json` 和 `digests.jsonl`。`--target` 后可传多个目录。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${TARGET:?}" --output results
```

- 双方必须独立完成自比较并得到 `PASS`，至少跑完一遍完整计划。默认保存每组输入、权重和参考检查点的 SHA-256 摘要。使用 `--no-digest` 或仅执行 `--check-env` 的报告无法比较。
- 设备型号、架构、Python、PyTorch、torch_npu、CANN、驱动版本和模型源码必须一致。所选模型、全部参数和各配置执行次数也必须一致。允许执行顺序、设备编号、时长和步数不同。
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

纯标准库可验证命令行、计划和报告规则。安装 CPU PyTorch 和 NumPy 后可验证三类小图、梯度、稀疏选块、因果关系和摘要往返。CPU 测试使用测试目录内的算子替身。仅在已确认的空闲 NPU 上显式指定 `TRAINING_TEST_DEVICE` 才会运行设备测试。

当前范围是模型综合压测。计算、数据及调度强化留作后续独立验证。

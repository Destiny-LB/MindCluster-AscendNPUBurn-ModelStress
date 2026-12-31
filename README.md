# MindCluster-AscendNPUBurn-ModelStress

在昇腾 NPU 投入训练前，通过可重复的语言模型前反向计算筛查静默数据损坏（SDC）。每个进程只用一张卡，独立建立参考并逐步比对。可在 CPU 上用指定的正常卡报告做离线复核。无需训练数据集、预训练权重或 Ascend NPU-Burn。

## 快速开始

用 Python 标准库预览模型和计划，不加载 PyTorch，也不访问设备。

```bash
python3 main.py --list-models
python3 main.py --smoke --list-cases
python3 main.py --list-cases
```

在已经配置 CANN、PyTorch、torch_npu 和 NumPy 的环境中，确认容器内的**逻辑卡号**并设置 `D`。先检查环境，再冒烟。确认两步分别返回 `ENV_OK` 和 `PASS`，且没有跳过用例后，再执行正式压测。

```bash
python3 main.py --device "${D:?}" --check-env
python3 main.py --device "${D:?}" --smoke
python3 main.py --device "${D:?}"
```

**正式压测默认每个用例有效测量 60 秒。** 默认覆盖三种模型、两个种子，每个组合运行一次完整模型和三种核心层输入，共 24 组，合计约 24 分钟有效压测。初始化、预热、建立参考与收尾会增加实际耗时。

用 `--case-duration` 设置每个用例的有效秒数。例如，每组 75 秒时，默认计划合计约 30 分钟有效压测。

```bash
python3 main.py --device "${D:?}" --case-duration 75
```

`--label` 只给报告添加标签，不选卡。`--check-env` 检查设备和所需的 torch_npu 接口。各算子形状、反向支持和确定性需要按所选范围在目标环境冒烟验证。三种模型的两种计算范围均有 CPU 小图测试。执行不支持的算子时保留错误，不自动回退到 CPU。

## 模型综合压测

默认执行 `--model all --scope full core`。每个模型和参数组合依次执行 Full、RU、CS、OU，每组独立预热、建参考和逐步校验。相同模型、层数、长度、种子和结构参数使用相同的 Transformer 权重和路由偏置。三个核心层用例只构建一次核心层权重。

```text
full   Token IDs → Embedding → Transformer × N → Final RMSNorm → LM Head
       → 下一词交叉熵 → 反向求全部权重梯度 → 逐步校验

core   激活 X → Transformer × N → 输出 Y
       → 从指定的 dY 反向求 dX 和全部层内权重梯度 → 逐步校验
```

- **完整模型**按种子生成 T+1 个 Token，前 T 个作输入，后 T 个作标签。强制第一个和第三个 Token 相同，让查表反向包含重复索引的梯度加和。Embedding 和 LM Head 使用独立权重，损失以 FP32 计算。
- **核心层**直接在最后一层输出上用 dY 做反向传播。省去嵌入、末层归一化、词表投影和交叉熵。X 和 dY 组内固定。三种输入分别覆盖独立随机、相邻相关和离群值。
- 两种范围均使用 BF16 训练张量，固定组内输入和权重，复用参考，不做跨批梯度累积、AdamW 更新、推理或卡间通信。

| `--model` | 默认计算路径 | full 检查点 | core 检查点 |
|---|---|---:|---:|
| `dense` | 1 层门控 GQA，16 个 Q 头、4 个 KV 头，头维 256，部分 RoPE 64 维，Dense SwiGLU | 36 | 27 |
| `mla_moe` | 1 层 MLA，低秩投影与展开、分组路由、专家重排、分组矩阵乘和共享专家 | 53 | 44 |
| `hybrid_moe` | 2 层串联，先分块线性注意力，再动态稀疏注意力。各层有独立的路由专家和共享专家 | 90 | 81 |

三种模型均采用隐藏维度 2,048，完整模型的词表为 32,768。两种范围均检查关键激活、分支梯度、输入梯度及参与计算的全部权重梯度。默认时长和输入组合用于训练前筛查，目前没有据此确定真实故障卡的检出率。

**Hybrid 的实现范围。** 线性层使用 ELU+1 正值特征、块内因果计算和跨块 FP32 累积的 KV 与 K 状态。稀疏层将序列按 64 个 Token 分块，每块首个查询按内容选择至多两个已完成的历史块，按索引读取 KV，与当前块的因果位置联合归一化。选择索引由各头共享。反向通过选中的 KV，离散选择不求导。`sparse.selected` 中的 -1 表示历史不足。这是两种计算路径的简化实现，未使用专用线性或稀疏融合算子。

### 配置与预算

| 参数 | 适用范围 | 默认值与可选值 |
|---|---|---|
| `--model` | 全部 | 默认 all，也可指定一个或多个模型 |
| `--scope` | 三个模型 | 默认 full core，单独选 full 只跑完整模型，单独选 core 默认只跑 RU |
| `--case-duration` | 正式压测 | 每个用例的有效测量时间，正整数秒，默认 60 |
| `--layers` | 三个模型 | 总层数，默认按上表。Dense 和 MLA-MoE 取正整数，Hybrid-MoE 按线性、稀疏交替，取正偶数 |
| `--seq-length` | 三个模型 | 默认 2048，可选 512、1024、2048、4096 |
| `--seed` | 三个模型 | 默认 35017、35041，可选 0 到 2⁶³−1 |
| `--ffn-width` | dense | 默认 6144，可选 4096、6144、8192 |
| `--experts` | 两个 MoE | 默认 64，可选 32、64 |
| `--topk` | 两个 MoE | 每个 Token 默认选 4 个路由专家，可选 2、4、8 |
| `--expert-width` | 两个 MoE | 每个路由专家及共享专家默认宽 512，可选 512、1024 |

- 冒烟 `--smoke` 每组固定测量 3 步，默认长度 512、种子 35003，共 12 组 36 步。冒烟和环境检查均不接收时长。
- 正式压测按计划执行一遍。每组建好参考后独立计时，达到指定时长时完成当前步的计算和校验。计时不含准备、首错取证、进度日志写入及组末等待摘要的时间。
- 计划有效测量时间约为用例数乘以单用例秒数。改变模型、种子或参数组合会改变用例数，可先用 `--list-cases` 核对计划。
- 多模型可显式写成 `--model mla_moe hybrid_moe`。参数必须适用于每个所选模型。自定义多个长度、种子等参数时组合执行。

### 控制核心层的 X 与 dY

| 报告中的 `variant` | 输入 X | 上游梯度 dY |
|---|---|---|
| `ru` | 标准正态 | 独立标准正态 |
| `cs` | 相邻 Token 一阶自回归，系数 0.9，匹配嵌入均方根 | 稀疏高幅，匹配 Full 输出梯度均方根 |
| `ou` | 稀疏高幅，匹配嵌入均方根 | 沿用 RU 的 dY |

X 和 dY 使用独立的 CPU 随机数生成器，种子分别为用例种子与 1、2 按位异或。稀疏高幅在标准正态张量中随机选取约 0.1% 的元素放大 32 倍，再整体缩放。尺度来自当前 Full 的有效参考 `embed` 和 `dout`，缩放后转为 BF16。取不到有效尺度时，CS 和 OU 记录 `MISSING_FULL_SCALES` 并跳过，RU 可独立测量。

指定任意核心层输入参数后，每个组合只跑一组自定义 Core（`custom`），仍按所选范围保留 Full。`--x-seed` 和 `--dy-seed` 可以分别固定其中一项，取值范围与 `--seed` 相同。未指定的另一项按 RU 规则生成。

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

默认报告保存在 `results/` 下，每次运行单独建目录。先看 `summary.json` 的 `status`、分模型统计 `by_model`、分范围统计 `by_scope` 和分输入统计 `by_variant`，再查 `events.jsonl` 中对应的用例。`checkpoints` 和 `args.training` 均按模型名、计算范围两级索引，例如 `checkpoints.dense.core`。多次重复基本层结构时，层内张量带有从 1 开始的层号。

| 状态 | 退出码 | 含义 |
|---|---:|---|
| `ENV_OK` | 0 | 环境检查通过，尚未测量 |
| `PASS` | 0 | 本次测量窗口内未发现不一致 |
| `MISMATCH` | 2 | 参考建立时出现异常并恢复，或测量时发现差异 |
| `PARTIAL` | 3 | 完成和跳过的用例数未覆盖全部计划 |
| `UNSTABLE_REFERENCE` | 3 | 至少一组无法建立有效参考 |
| `RUNTIME_ERROR` | 1 | 运行失败，查看 `error.log` |
| `INTERRUPTED` | 130 | 运行被中断 |

- **完成情况**可对照 `plan.json` 和 `summary.json` 中的计划组数 `planned_cases`、完成组数 `cases`、跳过组数 `skipped_cases`。跳过的用例没有测量结果。
- **异常率**按 `errors / steps` 计算。`errors` 是测量异常步数，同一步命中多个检查点只计一次。`total_errors` 还包含建立参考时的异常次数 `reference_errors`。
- **异常位置**可查 `DETAIL` 中的检查点、首个差异坐标、数据类型、期望值、实际值和异或值（BF16 为 4 位十六进制，FP32 为 8 位）。`CASE_DONE` 给出该组的异常步数、最长连续异常步数及检查点组合。每组只记录首次测量异常的 `MISMATCH` 事件，不能用事件条数代替异常步数。

综合压测报告在 `summary.json` 的 `args.training` 中记录模型结构和 FP32 检查点。`wall_s` 是本次执行的实际耗时，`measured_s` 是有效测量时间。`READY` 记录单用例目标秒数 `budget_s`（冒烟为 null）、参数量、参考字节数和初始化至建立参考的时间，仅 full 记录参考损失。默认配对计划的 Full `READY` 还记录生成 CS、OU 所用的均方根 `core_rms`。`CASE_DONE` 给出每秒 Token 和完整 Block 前反向次数。`MISMATCH` 记录首次测量差异出现时的组内及累积测量时间。

## 离线横向比较

同一张卡如果每次都算出相同的错误结果，自比较可能通过。可以在相同环境下用相同的参数组合分别压测基准卡和目标卡，再比较两次运行保存的输入和参考结果。比较过程只需要 Python 标准库，不占用 NPU。

将 `REF` 和 `TARGET` 分别设为已知正常卡和目标卡的**单次报告目录**。每个目录都要包含 `summary.json`、`plan.json` 和 `digests.jsonl`。`--target` 后可传多个目录。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${TARGET:?}" --output results
```

- 双方必须独立完成自比较并得到 `PASS`，至少跑完一遍完整计划。默认保存每组输入、权重和参考检查点的 SHA-256 摘要。使用 `--no-digest` 或仅执行 `--check-env` 的报告无法比较。
- 设备型号、架构、Python、PyTorch、torch_npu、CANN、驱动版本和模型源码必须一致。所选模型、全部参数和各配置执行次数也必须一致。允许执行顺序、设备编号、时长和步数不同。
- 容器内需能读取宿主机驱动的 `version.info`。默认目录为 `/usr/local/Ascend/driver`，也可通过 `ASCEND_DRIVER_HOME` 指定。缺失时横向比较会返回 `INCONCLUSIVE`。旧报告缺少 `variant` 字段，需用同一版代码重新采集两侧报告。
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

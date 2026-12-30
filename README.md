# MindCluster-AscendNPUBurn-ModelStress

本分支 `fault-lab` 用于向能访问真实故障卡的机器交付实验代码、配套对照和分析工具。仅需 CPU 或正常卡的独立实验保留在开发机。目标机 Agent 按 [代跑任务单](AGENTS.md) 执行指定实验，生成便于截图反馈的结果摘要。

面向昇腾 NPU 的模型级静默数据损坏（SDC）压测工具。通过重复执行 Transformer 模型的前向和反向传播，检查相同输入下的激活值、中间梯度和权重梯度是否一致。

- **单卡自比较**用于初筛。每张卡独立建立参考，逐步检查计算结果，记录出现差异的用例和检查点。
- **离线横向比较**用于复核。自比较通过后，用已知正常卡的报告作为基准，检查目标卡在相同输入下的参考结果是否与基准一致。

`main.py` 的全部压测用例可独立、离线运行，无需安装 Ascend NPU-Burn 或下载预训练权重。仅可选的 MatMul 到 MLA 对照实验需要上游安装包。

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
| [simplified_dense](sdc_lab/models/simplified_dense.py) | 多头注意力、全连接 SwiGLU、普通矩阵乘 | 10 | 12 | 4 |
| [simplified_qwen3](sdc_lab/models/simplified_qwen3.py) | 分组查询注意力、MoE 路由、分组矩阵乘 | 10 | 11 | 5 |
| [simplified_ds3](sdc_lab/models/simplified_ds3.py) | 多头潜在注意力（MLA）、分组路由、共享专家和路由专家 | 16 | 17 | 10 |

三个模型都检查第一处 RMSNorm 反向传播的两个位置。先采集转换前的 FP32 输入梯度 `d_norm1_input_fp32`，再采集转换后、残差相加前的 BF16 分支梯度 `d_norm1_input`。前者能发现转换时被舍入掩盖的差异，后者能发现转换后出现且在残差相加时消失的差异。原有 `d_norm1` 记录归一化输出的梯度，`dx` 记录合并后的输入梯度。第二处 RMSNorm 的 `d_norm2_input` 也在残差相加前采集。

Dense 和 Qwen3 另检查旋转后的 `Q_rope`，DS3 的 `Q` 已包含旋转分量。两个 MoE 模型在专家筛选前检查全部 FP32 `router_scores`，Qwen3 取 Softmax 输出，DS3 取加偏置前的 Sigmoid 输出。其余检查点使用 BF16。

`--model` 可选一个或多个模型，省略时默认使用 `simplified_qwen3`。指定 `all` 时，程序在同一张卡上交替执行各模型的用例。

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

### 投影层实验

下面四个用例集独立选择。省略 `--model` 时运行该实验的全部子图，原有三个模型和用例集不变。可用 `--list-cases` 查看每组的子图、维度、精度、数据分布和种子。先使用 `--smoke`，确认正常后去掉该参数做计时测试。自比较和离线横向比较沿用原有入口。

```bash
python3 main.py --suite projection --device "$D" --smoke
python3 main.py --suite transfer --device "$D" --smoke
python3 main.py --suite ffn_scaling --device "$D" --smoke
python3 main.py --suite mla_coverage --device "$D" --smoke
```

**projection** 默认 16 组、8 分钟。用 16 组正交组合覆盖几何配置、计算精度、数据分布、随机种子四个因素。每个因素有四个水平，任意两列的 16 种组合各出现一次。几何配置将子图和维度绑定，无法由此分离各维度的影响。保留每个子图的前向、中间梯度和权重梯度检查。

| 子图 | Tokens / Hidden / Width | 重点检查的投影 | 设计目的 |
|---|---|---|---|
| ffn_block | 4096 / 4096 / 11056 | Down | 大归约维度、方形输出 |
| ffn_block | 8192 / 2048 / 4096 | Gate + Up | 长序列、宽输出 |
| ffn_block | 129 / 2048 / 6145 | Down | 行数和归约维度都未对齐 |
| mla_projection | 8192 / 12288 / 576 | KV 压缩 | 大归约维度、窄输出，分拆 512 和 64 列前检查完整投影 |

- `fp32` 显式关闭 MatMul HF32，`hf32` 使用 FP32 存储并打开该开关。另测 `fp16` 和 `bf16`。每步结束恢复原开关。按指定精度计算，每组内部严格自比较，禁止跨精度比较结果。
- `normal` 使用标准正态输入和按输入宽度平方根倒数缩放的权重。`sparse` 在初始化张量中随机置零约 10%。`small`、`wide` 将目标投影的两个操作数分别乘以 1/8、8。种子为 2123 至 2126。
- 这是投影子图实验，不包含完整注意力或 MoE。两两覆盖不能保证命中依赖三个以上因素的故障，也不能从正常卡通过率推算故障检出率。

**transfer** 默认 11 组、5 分 30 秒。固定 4096 / 4096 / 11056 和种子 2123，研究同一形状从独立 MatMul 到 FFN 的变化。四组 `linear_probe` 只做前向对照，单独统计。其余七组包含反向。

| 子图 | 组数 | 对照条件 |
|---|---:|---|
| linear_probe | 4 | FP32 两个操作数标准差同时为 3、8、1，另测输入标准差 1、权重标准差 0.02 |
| swiglu_block | 1 | FP32 Gate/Up → SwiGLU → Down，权重标准差 0.02 |
| ffn_block | 4 | 在相同初始化基础上加入 RMSNorm 和残差，轮换四种精度 |
| ffn_block | 2 | FP32 复用 sigma3、sigma8 对照的 Down 权重，按行将 SwiGLU 输出均方根调至约 3、8 |

同一 `profile` 的 `sigma3` 或 `sigma8` 用例可核对摘要中的 `down_weight` 与 `weight.Wdown`。SwiGLU 激活保留非高斯分布。上游 NPU-Burn 从数据池抽取张量，此处只匹配形状、计算精度和分布条件。独立对照命中不能计作模型检出。只需子图时可指定 `--suite transfer --model swiglu_block ffn_block`。实验子图仅支持预设用例集。

**ffn_scaling** 使用 FP32 的 `ffn_block`，固定 4096 / 4096 / 11056 和 seed 2123。每组分别建立参考。冒烟共 15 步，默认单遍有效测量 2 分 30 秒，跳过组不计时。

|组|profile|归一化后 SwiGLU 倍率|Wdown 标准差|上游梯度 dy 倍率|
|---|---|---:|---:|---:|
|A|sigma1|1|1|1|
|D|sigma3|3|3|1|
|G|sigma8|8|8|1|
|O|sigma1_dy64|1|1|64|
|P|sigma8_dy_div64|8|8|1/64|

D、G 复用 transfer 的两组 FFN。A/O 和 G/P 分别保持全部前向检查点相同。预期 A/P 和 G/O 分别在 `d_gate_up`、`d_norm`、`dWgate_up` 产生相同摘要。`dx` 还含残差支路的梯度，不在此约束内。

**mla_coverage** 运行 MLA 的 KV 压缩子图，保留输入 RMSNorm、投影、512 列潜变量的 RMSNorm 和 64 列旋转位置编码输入，以及反向传播。每步检查 8 个张量。固定 8192 tokens、输出宽度 576，冒烟 36 步，默认单遍有效测量 6 分钟。

|组|精度|归约维度 H|分布|设计目的|
|---|---|---:|---|---|
|M01、M02|FP16|12288|unit、sp10raw|比较标准高斯与随机置零|
|M03|BF16|12288|unit|保留同形状的 BF16 对照|
|M04、M05|HF32|12288|unit、sp10raw|复用 FP16 两种分布条件|
|M06|HF32|12289|unit|与 M04 对照右边界|
|M07、M08|FP32|12288、12287|normal|用小幅度权重对照左边界|
|M09|FP16|12289|positive|输入与权重取绝对值，观察潜变量分支的小梯度|
|M10|BF16|12287|tail|输入与权重各约 0.1% 元素放大 32 倍，再将权重均方根调至 1|
|M11、M12|FP32|12289|inv6、inv-6|对投影激活和权重做互逆缩放，单独改变权重梯度幅度|

M01–M06 使用 seed 2123，M07–M12 使用 2136。`unit` 的权重标准差为 1。`sp10raw` 将输入和权重分别随机置零约 10%，输入归一化后再乘 √0.9。`normal` 的权重标准差为 1/√12288。同种子、同分布和精度下，以 H=12288 为中心截去或独立补入一列输入及一行权重，保持上游梯度不变。M11、M12 分别把归一化激活乘 64、除 64，权重反向缩放。预期仅 `dWkva` 不同，前者约为后者的 4096 倍。

候选来自 4 种精度 × 3 个 H × 7 种分布 × 2 个种子。前五组保留既有算子实验的形状、精度和分布类型，未复用原始张量。其余组根据正常卡两种子下的权重梯度计算耗时、极小梯度占比和投影峰值保留边界与数值对照。12 组覆盖 9 种精度与 H 的组合，不能据此推算检出率。

**对照分析** 适用于 `ffn_scaling` 和 `mla_coverage`。用 `python3 analyze.py --reference "$REF" --target "$TARGET"` 汇总同环境、同套件、同阶段、各执行一遍的两份报告。给两卡设置不同的 `--label`，保留默认摘要。脚本输出 `report.md` 和 `analysis.json`，区分参考分歧、跳过和测量异常。基准卡须自检通过。目标卡自检异常时仅分析组内记录，横向比较保留 INCONCLUSIVE。脚本成功退出只表示报告已生成。

### 可选对照实验 · 从 MatMul 到 MLA

实验四和实验六需要已有兼容的 Ascend NPU-Burn 26.2.0 环境。固定 FP16、8192 × 12288 × 576。A 直接调用上游 `MatmulOp.subcase_run`，采用命令行的直接初始化方式和独立校验流。为便于配对，固定随机种子并单独执行这一个子用例。无法还原历史整套运行的随机状态。

|组|计算内容|输入条件|
|---|---|---|
|A|上游原生子用例|直接生成 FP16 标准高斯操作数，单份参考|
|B|项目自比较，独立 MatMul|复用 A 的两块张量|
|C|增加分拆、潜变量 RMSNorm 与拼接|复用 A 的两块张量|
|D|增加反向传播|复用 A 的两块张量|
|E|完整 MLA 投影，增加输入 RMSNorm|复用 A 的原始输入及权重，归一化后参与投影|
|F|完整 MLA 投影|使用 unit 初始化，seed 2123 对应 M01|

B–F 沿用项目的参考仲裁和张量比较，D–F 共用上游梯度。每组采用相同步数以控制目标投影执行次数，单独统计参考阶段。A 的计时包含数据准备和建参考，不能直接与 B–F 的测量时间比较。每卡使用单独的新输出目录。

```bash
python3 -m sdc_lab.mla_bridge --device "$D" --label "$LABEL" --output "$OUT" --steps 2100 --seed 2123
python3 analyze.py --bridge --reference "$REF" --target "$TARGET" --output "$RESULTS"
```

冒烟用 `--steps 3`。第二轮用 `--seed 2136 --reverse`，在 A 之后反序执行。仅配对同轮报告，目标卡未通过自检时保留分组证据，不判定横向结果。若 A 未复现历史差异，无法推断哪一步改变了故障触发条件。

### 实验六 · MLA 连续投影与校验

比较不同执行节奏下的异常步率。沿用实验四的 FP16 形状和上游原生 A。B–I 共用 A 的输入和权重，每组独立建立参考。所有组都检查每份 KV 输出，记录首次异常步、各检查点计数和输出虚拟地址复用。单独汇报参考异常和跳过组。

|组|执行方式|比较内容|
|---|---|---|
|A|NPU-Burn 原生 MatmulOp，单份参考|原生校验|
|B|逐步同步|KV|
|C|独立校验流，10 个队列槽位，复用前等待校验完成|KV|
|D|KV 拆分、潜变量 RMSNorm、拼接，逐步同步|测量仅 KV，建立参考时检查三项|
|E|同 D 的前向计算|KV、kv_norm、rope_input|
|F、G|每 4、16 次投影后按批校验，保留尾批|各份 KV|
|H|同步校验后主机等待，尝试匹配 D 的周期|KV|
|I|逐步同步，保留最近 10 份输出|KV|

每卡启动独立进程。D 是核实后的逻辑卡号，LABEL 标识物理卡，OUT 是本次运行的新目录。可用 `--burn-root` 指向已有的 ascend_npu_burn 包目录。

```bash
python3 -B -m sdc_lab.mla_continuity --device "$D" --label "$LABEL" --output "$OUT" --steps 2100 --seed 2123
python3 analyze.py --continuity --reference "$REF" --target "$TARGET" --output "$RESULTS"
```

冒烟改用 `--steps 36`。第二轮改用 `--seed 2136 --reverse`，A 后从 I 到 B 反序执行。另用 `--steps 96 --profile` 独立采集设备时间线。每轮新建目录，REF、TARGET 分别指向同阶段的两份 continuity.json 所在目录。自检退出码 0、2、3 分别表示通过、发现差异、存在无法建立参考的组。分析成功退出只表示已生成 report.md 和 analysis.json。目标自检异常时横向结果为 INCONCLUSIVE。

- 先核实 A、B 是否复现。B/I 对照输出复用，I/C 对照校验调度，D/H 对照后处理与等待。检查实际地址数和周期偏差。虚拟地址数不能定位硬件单元，保留输出也会改变内存占用。
- H 用本组 KV 参考额外测量 D 三次各 96 步、H 一次 128 步。校准异常会影响自检，单独统计。A 计时包含初始化和参考建立。性能采集按每组第 17 到 81 次投影开始之间的 64 个间隔计算，间隙指上一次投影结束到下一次开始的时间。若内核数量或格式不符，保留原始采集并标明不可用。
- 本实验研究投影子图的检出条件。不要把原生 A 单独命中计为模型检出，也不要将采集轮和正式轮合并计算异常率。

### 实验七 · MLA 前向调度

同一张卡、相同输入下，改变投影、后处理和校验的执行顺序。研究哪种调度能将单独投影观察到的异常带到 MLA 前向子图。使用已有的 PyTorch 昇腾环境即可，不依赖 NPU-Burn 安装包。

每轮默认运行四套配置，每套均为 8192 tokens、输出宽度 576。每套固定一对输入和权重，重复计算。每组独立建立参考。可用 `--case` 单选配置。

|配置|精度|隐藏宽度|输入、权重|
|---|---|---:|---|
|control|FP16|12288|按实验六的直接初始化顺序生成标准高斯操作数|
|model|FP16|12288|使用项目 MLA 的 normal 初始化，输入先做 RMSNorm，权重标准差为隐藏宽度平方根的倒数|
|bf16|BF16|12288|同 model，改变精度|
|edge|BF16|12289|同 bf16，在原始输入和权重上扩展一列和一行，再归一化输入|

输入归一化在计时前完成。A 只校验独立投影 KV，作为对照单独报告。B–F 每份都检查 kv、kv_norm、rope_input 和拼接输出 out。每批是多次独立前向，保留原始矩阵形状，末批不足 16 份也全部比较。

|组|计算顺序|校验|
|---|---|---|
|A|仅投影|独立流逐份，队列深度 10|
|B|投影后立即拆分、RMSNorm 和拼接|逐份同步|
|C|同 B|独立流逐份，队列深度 10|
|D|连续完成 16 个 B 前向|整批同步|
|E|连续投影 16 次，再依次完成各自的后处理|整批同步|
|F|同 E|独立流整批，队列深度 2 批|

每张卡在同一版本下运行。D 是逻辑卡号，LABEL 为物理卡标签，OUT 为各卡独立的结果根目录。先用新目录冒烟，再交叉两个种子和两种顺序，最后单独采集时间线。反序翻转全部组次，包含配置顺序。

```bash
run=("${PY:-python3}" -B -m sdc_lab.mla_schedule --device "$D" --label "$LABEL")
"${run[@]}" --output "$OUT/smoke" --steps 36
"${run[@]}" --output "$OUT/f1" --steps 2100 --seed 2123
"${run[@]}" --output "$OUT/r2" --steps 2100 --seed 2136 --reverse
"${run[@]}" --output "$OUT/r1" --steps 2100 --seed 2123 --reverse
"${run[@]}" --output "$OUT/f2" --steps 2100 --seed 2136
"${run[@]}" --output "$OUT/timing" --steps 96 --profile
```

逐阶段保存 schedule.json。自检退出 0 表示 PASS，2 表示 MISMATCH，3 表示至少一组无法建立参考。每步多键异常只计一步。参考异常与测量异常分开，跳过组不计入测量分母。分析时把 REF、TARGET 指向两张卡的结果根目录。

```bash
python3 analyze.py --schedule --reference "$REF/f1" --target "$TARGET/f1"
python3 analyze.py --schedule-matrix --reference "$REF" --target "$TARGET"
python3 analyze.py --schedule --reference "$REF/timing" --target "$TARGET/timing"
```

四轮汇总逐配置列出每组相对 B 新增和漏掉的命中轮，只比较两组均完成测量的同一轮。先看 B/C 的逐份异步、D/E 的投影重排，再看 E/F 的整批异步。输出地址复用与执行顺序可能同时变化，需要结合实际地址数和投影间隙解释。目标自检异常时仍保留组内证据，横向结果为 INCONCLUSIVE。四轮用于研究本卡复现情况，不估计整个卡群的检出率。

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

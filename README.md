# MindCluster-AscendNPUBurn-ModelStress

[GitHub](https://github.com/Destiny-LB/MindCluster-AscendNPUBurn-ModelStress) 是主仓库，[GitCode](https://gitcode.com/qq_18720559/MindCluster-AscendNPUBurn-ModelStress) 是镜像。[GitHub Actions](https://github.com/Destiny-LB/MindCluster-AscendNPUBurn-ModelStress/actions/workflows/mirror-gitcode.yml) 会将分支和标签从 GitHub 单向同步到 GitCode，包括删除和强制更新。请只向 GitHub 提交变更。

独立的单卡模型级 SDC 压测工具。使用固定输入、随机权重和固定上游梯度，重复计算模型前向、反向和权重梯度，通过同卡自比较检测计算不一致。

唯一运行入口为 `main.py`。自比较需要可用的昇腾 NPU、CANN、PyTorch 和 torch_npu。离线横向比较只需 Python 标准库。无需安装 Ascend NPU-Burn、下载预训练权重或修改其他项目。

**代跑 Agent 请先读 [AGENTS.md](AGENTS.md)**。复用已有的 CANN、PyTorch、torch_npu 环境。运行时不需要联网。

## 实验模型

| 模型标识 | 计算路径 | 默认序列长度 | 参考结果 |
|---|---|---|---|
| [simplified_qwen3](sdc_lab/models/simplified_qwen3.py) | BF16 单层 MoE 前向和反向 | 128、512、2048、4096 | 8 个前向、8 个反向及 5 个权重梯度张量 |
| [simplified_ds3](sdc_lab/models/simplified_ds3.py) | BF16 展开式 MLA、分组路由、共享专家与路由专家 | 128、512、2048、4096 | 15 个前向、14 个反向及 10 个权重梯度张量 |
| [simplified_dense](sdc_lab/models/simplified_dense.py) | BF16 标准多头注意力、全连接 SwiGLU | 128、512、2048、4096 | 9 个前向、9 个反向及 4 个权重梯度张量 |

三个模型均使用单层、批量 1、随机权重、固定输入和固定上游梯度，无优化器。Qwen3 默认采用 2048 隐藏维、32 个 Q 头、4 个 KV 头、128 头维和 128 选 8 的专家路由，专家中间维度默认为 768。

### simplified_dense

Dense 是无路由的对照用例。固定隐藏维 2048，16 个独立的 Q/K/V 头，每头 128 维，采用前置 RMSNorm、RoPE、因果融合注意力和两条残差。默认每个 Token 经过相同的 6144 维 SwiGLU，矩阵乘使用普通 MatMul。宽度取自 Qwen3 每 Token 的 8 × 768 激活专家宽度，便于对照；两者的头数、投影维度与权重访存量仍有差异。Dense 不依赖 MoE 算子。

### simplified_ds3

依据 [DeepSeek-V3 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) 和 [官方推理实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) 设计单卡压测用例。选取一个 MoE 层，隐藏维缩至 2048，注意力头数缩至 16，单个路由专家中间维默认缩至 512，以便同时保留权重、参考值及本轮梯度。

- **MLA** 保留 Q 和 KV 低秩投影（1536、512），每头 128 维非旋转分量加 64 维 RoPE 分量。展开 K/V 后执行因果融合注意力。将 128 维 V 补零至 192 维，计算后裁掉填充。只跑训练式全序列前反向，未实现 KV 缓存、长上下文 YaRN 或 FP8。
- **MoE** 默认设置 256 个路由专家，分 8 组。按每组最高两项的和选 4 组，再选 8 个专家。固定合成偏置只参与筛选，原始 Sigmoid 分数归一化后乘 2.5。另有 1 个始终激活的共享专家。
- **检查点** 覆盖低秩投影、Q/K/V、专家编号与权重、共享专家和分组矩阵乘。新增 `d_swiglu`，与 `d_gmm1`、`dW1` 一起观察反向传播。专家编号 0–255 可用 BF16 精确表示，计算分发仍使用整数。检查点间的异常共现不能直接定位硬件故障。

## 用例库与单卡调度

[用例库](cases/) 收录 910B4 上完成过模型验证的配置。用例筛选在离线实验中完成，正式执行无需 Profiler。每个模型目录包含以下三个 JSON 文件。表中数字为用例执行次数，同一配置可以在不同轮次重复。

| `--suite` | 用途 | Dense | Qwen3 | DS3 | 全模型合计 |
|---|---|---:|---:|---:|---:|
| `baseline` | 原有长度与种子的组合 | 8 | 8 | 8 | 24 |
| `coverage` | Dense 边界与 MoE 五因子联合覆盖 | 16 | 36 | 36 | 88 |
| `rotation` | 三轮巡检，每轮覆盖 MoE 五因子的全部两两组合 | 39 | 66 | 66 | 171 |

- `coverage` 中 Dense 保留 16 组扩展方案，覆盖当时实测的 9 类调度、35 个可行参数对和 84 种逐层余数特征。`rotation` 中 Dense 每轮 13 组，三轮遍历 33 种配置。
- `coverage` 对每个 MoE 模型联合选择序列长度、专家数、TopK、种子和路由专家宽度。在 128、512、2048 Token 的候选范围内，每个模型覆盖 114 种两两参数组合与 27 种长度、专家数和 TopK 组合。DS3 的 36 组中含一组 4096 Token 长序列用例。
- 在 910B4 的筛选实验中，全模型 88 组覆盖 42 类关键任务调度组合、232 种普通矩阵乘形状及 8,070 种 GMM 逻辑子矩阵形状。矩阵形状按 (M,K,N) 去重，GMM 使用非空专家实际负载。
- `rotation` 每轮 **57 组**（Dense 13、Qwen3 22、DS3 22）。每个 MoE 模型每轮覆盖 114 种两两组合，组合的出现次数可以不同。每轮均包含 6 组曾检出差异的配置。三轮共 171 个执行位置，去重后 155 组，包含完整的 `coverage` 88 组。
- 在同一 910B4 筛选实验中，三轮累计覆盖 322 种普通矩阵乘形状及 12,816 种 GMM 逻辑子矩阵形状。每轮单独覆盖 42 类关键任务调度组合。
- 以上是历史实验观察值。硬件、CANN 或框架变化后应重新核验。不能用逻辑形状覆盖率估计故障检出率。

```bash
python3 main.py --model all --suite coverage --list-cases
python3 main.py --model all --suite coverage --device "${D:?}" --smoke
python3 main.py --model all --suite coverage --device "${D:?}"
python3 main.py --model all --suite rotation --round 1 --device "${D:?}"
```

一次调用只用一张卡。`--model` 可指定一个或多个模型，或单独使用 `all`。按模型顺序交替执行，每次完整运行一个用例。较短的列表结束后继续其余列表。先完成当轮所有模型再进入下一轮。每个模型内部保持用例文件顺序，切换配置时重新生成独立模型和参考。

- 指定用例库时默认只执行一遍。三个用例库均默认每组 30 秒。可用 `--case-duration` 覆盖。有效测量时间不含初始化、参考建立和异常取证。
- `--model all --suite baseline` 有效测量 **12 分钟**（每个模型 8 组，各 4 分钟）。
- `--model all --suite coverage` 有效测量 **44 分钟**（Dense 8 分钟，Qwen3、DS3 各 18 分钟）。
- `--model all --suite rotation` 依次执行三轮，有效测量 **85 分 30 秒**。单轮巡检用 `--round 1`、`--round 2` 或 `--round 3`，每轮 **28 分 30 秒**。每次调用独立，巡检任务需记录已完成的轮号，下次显式指定下一轮。
- 显式传入 `--duration` 时，所选计划共用一个有效测量时间预算，到期截断，未到期则循环。只跑一遍完整计划时省略它，避免最后一组被截短。每次调用的 `--smoke` 均为每个选中用例测 3 步，只走一遍。
- `--list-cases` 离线输出一遍计划的 JSON 数组，不需要 torch 或 NPU。`--check-env` 检查全部所选模型所需接口。用例库不能同时指定手动参数。

### 手动参数

不指定 `--suite` 时，沿用原手动模式。可给下列参数传多个值，按各维笛卡尔积生成用例。所有选中的模型均须支持所传的参数。

| 模型 | 参数 | 支持值 | 默认 |
|---|---|---|---|
| 所有 | `--seq-length` | 128、512、2048、4096，Dense 另支持 127、129、511、513、2047、2049 | 原四种长度 |
| 所有 | `--seed` | 0 到 2⁶³−1 | 2123、2124 |
| Dense | `--ffn-width` | 6142 至 6146 | 6144 |
| Qwen3、DS3 | `--experts` | 64、128、256 | Qwen3 为 128，DS3 为 256 |
| Qwen3、DS3 | `--topk` | 2、4、8 | 8 |
| Qwen3 | `--expert-width` | 766 至 770 | 768 |
| DS3 | `--expert-width` | 510 至 514 | 512 |

```bash
python3 main.py --model simplified_dense --seq-length 129 --ffn-width 6143 --seed 2123 --smoke --device "${D:?}"
python3 main.py --model simplified_qwen3 simplified_ds3 --seq-length 512 --experts 64 128 --topk 2 8 --seed 2123 --list-cases
```

`--expert-width` 只调整路由专家。先按默认宽度生成权重、输入和上游梯度，再对 Gate、Up、Down 的中间通道成对裁剪或扩展，保持同一模型其他参数相同时的路由输入一致。DS3 共享专家宽度固定为 512。

手动新组合未必经过硬件实测。默认冒烟选择 512 Token 和种子 2123。奇数 FFN 或路由专家宽度下，核对权重梯度原始形状后，连续展平再按位比较，差异记录仍使用原坐标。

### 原有单模型调用

```bash
python3 main.py --list-models
python3 main.py --help
```

上述命令在没有 torch 的主机上也可运行。省略 `--model` 时默认使用 `simplified_qwen3`。在 NPU 容器中确认逻辑设备编号并设定环境变量 D 后，可运行单组冒烟。

```bash
python3 main.py --model simplified_dense --device "${D:?}" --smoke
python3 main.py --model simplified_qwen3 --device "${D:?}" --smoke
python3 main.py --model simplified_ds3 --device "${D:?}" --smoke
```

手动模式默认按序列长度和种子 2123、2124 轮换。每组预热一次，预热结果不参与参考选择。随后执行两次独立的同卡前反向计算 A、B。

1. A、B 的全部检查点均为有限值且对应结果完全一致时，采用 A 作为参考。
2. 出现差异或非有限值时保留证据，再计算一次 C。若 A 与 C 或 B 与 C 的全部检查点一致且均为有限值，采用这一对中的首份完整结果。不会逐张量拼接参考。即使仲裁成功，本次运行也会报告异常。
3. 找不到一致且有限的两份结果时，记录 `CASE_SKIPPED`，不计入已完成组数或测量时间，默认继续下一组。指定总时长时，若整个计划循环均无可测用例则结束，避免无限循环。

测量时每步精确比较激活值和中间梯度，权重梯度按 INT64 位模式全量比较。每组仅在首次测量异常时写入 `MISMATCH` 和 `DETAIL`，记录该步所有异常检查点的差异，不追加复算。后续每一步继续与同一参考全量比较，出现新检查点也只计入统计。连续异常默认不会终止该组或后续用例。参考阶段的取证与测量阶段相互独立。显式使用 `--stop-on-error` 时，在首次参考异常完成仲裁或首次测量异常完成取证后停止。重复、稳定的错误可能污染参考，非确定性也可能产生差异。单次结果不能判定硬件是否健康。

下例依次测量 4 个序列长度与 2 个种子的组合，每组 60 秒，总有效测量时间 480 秒。若总时长超过一轮，按相同顺序循环。默认总时长为 3600 秒。

```bash
python3 main.py --model simplified_qwen3 --device "${D:?}" \
    --seq-length 128 512 2048 4096 --seed 2123 2124 --duration 480 --case-duration 60
```

## 结果与状态

默认报告写入 `results/<模型名>_npu<逻辑编号>_<UTC时间>/`。每次运行产生一个目录。多模型目录以 `multi` 开头。`plan.json` 保存一遍计划，`summary.json` 的 `planned_cases` 是计划长度，`cases` 是实际完成组数，`by_model` 记录逐模型统计。`events.jsonl` 包含模型、轮次 `round`、轮内序号 `slot`、计划循环次数 `cycle` 及参数。`CASE_DONE.case_errors` 是本组异常迭代数，`errors` 仅累计测量阶段异常迭代。运行时异常另存 `error.log`。实验产物留在本地。

每个 `CASE_DONE` 汇总本次用例的测量结果。相同配置再次执行时重新统计和取证。

- `case_error_rate` 为异常步数占本组测量步数的比例，范围 0 到 1。`max_error_streak` 为最长连续异常步数，遇到正常步就重新计数。
- `checkpoint_errors` 按检查点累计异常步数，同一步可以命中多个检查点。`error_signatures` 按同一步命中的完整检查点组合汇总，所有组合的 count 之和等于 `case_errors`。
- `MISMATCH` 事件数只反映有测量异常的用例次数。运行中可查看最近的 `PROGRESS`，其中的 `case_errors`、`checkpoint_errors` 和 `max_error_streak` 是当前用例的阶段统计。中断的用例可能没有 `CASE_DONE`。

全局及 `by_model` 均记录以下统计。

- `reference_errors` 按进入仲裁的用例次数计数。一次仲裁即使涉及多个检查点也只计一次。`skipped_cases` 是其中未建立参考的次数。跳过的用例没有测量步数，不能当作零异常用例。
- `total_errors` 为 `reference_errors + errors`，不重复加上跳过次数。测量异常率只用 `errors / steps`，没有测量步数时不计算。
- `READY.pair` 标明采用的参考对 AB、AC 或 BC。`REFERENCE_ARBITRATION` 记录三对比较的差异键及仲裁结果，`pair=null` 表示无有效参考。参考阶段 `DETAIL` 中的 expected 和 actual 分别来自 A、B，不能据此认定哪次计算正确。

| 退出码 | 状态 | 说明 |
|---|---|---|
| 0 | ENV_OK / PASS | 环境入口可用 / 测试窗口内未观测到差异 |
| 1 | RUNTIME_ERROR | 检查异常堆栈和依赖 |
| 2 | MISMATCH | 参考异常经仲裁恢复，或测量出现差异。参数解析错误也可能退出 2，请核对报告 |
| 3 | UNSTABLE_REFERENCE | 计划执行结束时存在因未建立参考而跳过的用例，或按首错停止。若发生其他提前终止，另核对 skipped_cases |
| 130 | INTERRUPTED | 用户中断 |

## 离线横向比较

单卡冒烟和正式压测默认异步生成 `digests.jsonl`。每次建立有效参考后采集一次，覆盖权重、输入、上游梯度、RoPE、掩码、适用的路由偏置和所有参考检查点。四个工作线程分别使用独立 NPU 流，按张量逻辑连续顺序分块读回 CPU，保存类型、形状及原始字节的 SHA-256。切换用例前等待写入完成，采集出错会终止运行并保留错误。每步自比较规则保持不变。

- `summary.json` 的 `digests.cases` 记录已写入组数，`collection_s` 是后台采集累计时间，`wait_s` 是组尾等待时间。采集可与测量重叠，不能把两者直接相加。三步冒烟可能要等待较长时间。
- `--no-digest` 仅运行原有自比较。此类报告、环境检查目录和没有摘要的旧报告无法用于横向比较。
- 由用户指定已知正常卡的一次完整报告作为基准。把每个报告目录中的 `summary.json`、`plan.json` 和 `digests.jsonl` 放在一起，建议保留 `events.jsonl` 便于追溯。使用具体的报告目录，支持一次指定多个目标。比较只用 Python 标准库，不启动设备。

```bash
python3 main.py --compare --reference "$REF" --target "$TARGET1" "$TARGET2" --output results
```

### 配对和判定

1. 双方自比较须为 PASS，无参考异常、测量异常或跳过，至少完成一遍全部计划，摘要完整。用相同报告或其副本与自身比较无效。
2. 比较设备型号、架构、Python、torch、torch_npu、CANN、驱动版本和模型目录源码摘要。容器需能读取 CANN 版本及驱动的 `version.info`。元数据缺失时无法判定。设备编号、卡标签、可见卡数不参与匹配。
3. 套件、模型、轮次、Tokens、Seed、FFN 宽度或专家数、TopK、专家宽度，以及计划和实际执行的各配置次数都必须相同。手动用例只和手动用例比较。允许顺序、时长、迭代步数不同。限定总时长时，若两边重复次数不同则无法配对。整套与单轮、全集与子集均不做部分比较。
4. 对每组先比较输入。输入不同就记录输入差异，跳过该组输出判定。输入相同时比较全部参考输出。逐组结果保留完整参数、双方用例编号和差异键。摘要不能还原具体差异元素。

结果单独写入 `results/compare_<UTC时间>/summary.json`，不改写原报告。多个目标独立判定，总状态按下表从上至下取最先出现的一项。基准无效时整次比较停止。

| 横向状态 | 退出码 | 含义 |
|---|---:|---|
| MISMATCH | 2 | 输入相同，至少一个参考输出不同 |
| INPUT_MISMATCH | 2 | 输入或权重不同 |
| INCONCLUSIVE | 3 | 自比较未通过、报告缺失或无效、用例未跑全等 |
| INCOMPATIBLE | 3 | 环境、计划或重复次数不同，详见 environment、suites、missing_plan、extra_plan、missing、extra |
| PASS | 0 | 全部可比且逐项一致 |

比较报告写入失败退出 1。横向不一致只能证明与所选基准有差异。两卡发生同样的稳定错误可能同时通过两种检查。

## 增加模型

1. 在 [sdc_lab/models](sdc_lab/models) 新增模块。声明支持的 `LENGTHS`、`SMOKE_LENGTH`、有序且唯一的检查点名称 `KEYS` 和其中需按位比较的 `DW`。用 `INPUTS` 声明所有非权重输入的属性名，`Model.weights` 的顺序须与 `DW` 一致。输入、权重及参考在当前用例完成前须保持不变。
2. 模块实现 `setup(index)`，延迟加载 NPU 依赖并绑定指定逻辑设备，返回含 `missing_ops` 的环境信息。实现 `Model(tokens, seed).run()`，返回以检查点名称为键的 BF16 张量字典。参考与每轮结果必须保持独立。需要参数时，用 `PARAMETERS` 声明参数名、默认值与合法取值，以同名关键字传给构造函数，避免修改模块全局常量。
3. 在 [模型注册表](sdc_lab/models/__init__.py) 注册。`main.py` 自动识别已注册模型。复用 [用例定义](sdc_lab/cases.py)、[执行逻辑](sdc_lab/execution.py)、[比较](sdc_lab/compare.py) 和 [报告](sdc_lab/report.py)，避免将模型特有的算子加入通用入口。
4. 在 `cases/<模型名>/` 下添加用例文件。顶层字段为 `model`、`suite`、`rounds`。每轮为非空列表，每组显式填写整数 `tokens`、`seed` 和该模型全部参数。仅 rotation 允许多轮，同轮不允许重复。手动参数维度须在命令行注册。
5. 执行 `python3 -m unittest discover -s tests -v` 验证通用逻辑。设定环境变量 `DENSE_TEST_DEVICE` 后同一命令还会将 Dense 输出、输入梯度和四组权重梯度与独立 CPU FP32 实现对照。该参考测试的误差阈值只用于验证模型，实际压测始终精确比较。设定 `SUITE_TEST_DEVICE` 可对全部用例去重后逐一验证模型输出和自比较。

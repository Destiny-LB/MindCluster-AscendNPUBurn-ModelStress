# MindCluster-AscendNPUBurn-ModelStress-Patch

独立的单卡模型级 SDC 压测工具。使用固定输入、随机权重和固定上游梯度，重复计算模型前向、反向和权重梯度，通过同卡自比较检测计算不一致。

唯一运行入口为 `main.py`。运行环境需要可用的昇腾 NPU、CANN、PyTorch 和 torch_npu。无需安装 Ascend NPU-Burn、下载预训练权重或修改其他项目。

**代跑 Agent 请先读 [AGENTS.md](AGENTS.md)**。复用已有的 CANN、PyTorch、torch_npu 环境。运行时不需要联网。

## 实验模型

| 模型标识 | 计算路径 | 默认序列长度 | 参考结果 |
|---|---|---|---|
| [simplified_qwen3](sdc_lab/models/simplified_qwen3.py) | BF16 单层 MoE 前向和反向 | 128、512、2048、4096 | 8 个前向、8 个反向及 5 个权重梯度张量 |
| [simplified_ds3](sdc_lab/models/simplified_ds3.py) | BF16 展开式 MLA、分组路由、共享专家与路由专家 | 128、512、2048、4096 | 15 个前向、14 个反向及 10 个权重梯度张量 |
| [simplified_dense](sdc_lab/models/simplified_dense.py) | BF16 标准多头注意力、全连接 SwiGLU | 128、512、2048、4096 | 9 个前向、9 个反向及 4 个权重梯度张量 |

三个模型均使用单层、批量 1、随机权重、固定输入和固定上游梯度，无优化器。Qwen3 采用 2048 隐藏维、32 个 Q 头、4 个 KV 头、128 头维和 128 选 8 的专家路由，专家中间维度为 768。

### simplified_dense

Dense 是无路由的对照用例。固定隐藏维 2048，16 个独立的 Q/K/V 头，每头 128 维，采用前置 RMSNorm、RoPE、因果融合注意力和两条残差。每个 Token 经过相同的 6144 维 SwiGLU，矩阵乘使用普通 MatMul。宽度取自 Qwen3 每 Token 的 8 × 768 激活专家宽度，便于对照；两者的头数、投影维度与权重访存量仍有差异。Dense 不依赖 MoE 算子。

### simplified_ds3

依据 [DeepSeek-V3 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) 和 [官方推理实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) 设计单卡压测用例。选取一个 MoE 层，隐藏维缩至 2048，注意力头数缩至 16，单个专家中间维缩至 512，以便同时保留权重、参考值及本轮梯度。

- **MLA** 保留 Q 和 KV 低秩投影（1536、512），每头 128 维非旋转分量加 64 维 RoPE 分量。展开 K/V 后执行因果融合注意力。将 128 维 V 补零至 192 维，计算后裁掉填充。只跑训练式全序列前反向，未实现 KV 缓存、长上下文 YaRN 或 FP8。
- **MoE** 设置 256 个路由专家，分 8 组。按每组最高两项的和选 4 组，再选 8 个专家。固定合成偏置只参与筛选，原始 Sigmoid 分数归一化后乘 2.5。另有 1 个始终激活的共享专家。
- **检查点** 覆盖低秩投影、Q/K/V、专家编号与权重、共享专家和分组矩阵乘。新增 `d_swiglu`，与 `d_gmm1`、`dW1` 一起观察反向传播。专家编号 0–255 可用 BF16 精确表示，计算分发仍使用整数。检查点间的异常共现不能直接定位硬件故障。

## 运行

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

默认按序列长度和种子 2123、2124 轮换。每组先预热，生成同卡参考并检查有限性，连续 5 次一致才进入测量。每步精确比较激活值和中间梯度，权重梯度按 INT64 位模式全量比较。发现差异后记录现场并复算 3 次。重复、稳定的错误可能污染参考，非确定性也可能产生差异。单次结果不能判定硬件是否健康。

每次调用在一张卡上运行一个模型。下例依次测量 4 个序列长度与 2 个种子的组合，每组 60 秒，总有效测量时间 480 秒。若总时长超过一轮，按相同顺序循环。默认总时长为 3600 秒。

```bash
python3 main.py --model simplified_qwen3 --device "${D:?}" \
    --seq-length 128 512 2048 4096 --seed 2123 2124 --duration 480 --case-duration 60
```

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
2. 模块实现 `setup(index)`，延迟加载 NPU 依赖并绑定指定逻辑设备，返回含 `missing_ops` 的环境信息。实现 `Model(tokens, seed).run()`，返回以检查点名称为键的 BF16 张量字典。参考与每轮结果必须保持独立。打包比较要求权重梯度最后一维能被 4 整除。
3. 在 [模型注册表](sdc_lab/models/__init__.py) 注册。`main.py` 自动识别已注册模型。复用 [用例定义](sdc_lab/cases.py)、[执行逻辑](sdc_lab/execution.py)、[比较](sdc_lab/compare.py) 和 [报告](sdc_lab/report.py)，避免将模型特有的算子加入通用入口。
4. 执行 `python3 -m unittest discover -s tests -v` 验证通用逻辑。设定环境变量 `DENSE_TEST_DEVICE` 后同一命令还会将 Dense 输出、输入梯度和四组权重梯度与独立 CPU FP32 实现对照。该参考测试的误差阈值只用于验证模型，实际压测始终精确比较。

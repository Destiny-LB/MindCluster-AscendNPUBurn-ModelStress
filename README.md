# MindCluster-AscendNPUBurn-ModelStress

本分支 `block-stress` 用于单层 Transformer Block 压测与历史故障回归。

面向昇腾 NPU 的模型级静默数据损坏（SDC）压测工具。通过重复执行 Transformer 模型的前向和反向传播，检查相同输入下的激活值、中间梯度和权重梯度是否一致。

- **单卡自比较**用于初筛。每张卡独立建立参考，逐步检查计算结果，记录出现差异的用例和检查点。
- **离线横向比较**用于复核。自比较通过后，用已知正常卡的报告作为基准，检查目标卡在相同输入下的参考结果是否与基准一致。

项目可独立、离线运行，无需安装 Ascend NPU-Burn 或下载预训练权重。

## 快速开始

在已配置 CANN、PyTorch、torch_npu 和 NumPy 的昇腾环境中，进入项目根目录。每次调用只使用一张 NPU。以下命令用 `baseline` 验证完整 Block、连续 FFN、MLA 和 GMM 梯度。下面假设目标卡在当前环境中的**逻辑编号**为 `0`，请按实际映射修改 `D`。`--label` 只给报告添加标签。

```bash
D=0
python3 main.py --model all --suite baseline --device "$D" --check-env
```

环境检查返回 `ENV_OK` 后，先对同一套用例做冒烟测试。完整 Block 每组测量 3 步，连续计算每组测量 3 个窗口，合计 54 组、1389 步。

```bash
python3 main.py --model all --suite baseline --device "$D" --smoke
```

冒烟通过后，去掉 `--smoke` 运行完整压测。默认有效测量时间为 27 分钟。终端的 `Report` 行会打印本次报告目录。

```bash
python3 main.py --model all --suite baseline --device "$D"
```

只想先验证一组前反向计算时，可以运行 `python3 main.py --model simplified_qwen --device "$D" --smoke`。

## 选择模型和用例集

三个模型的完整 Block 均使用 BF16，批量大小为 1。Dense 还提供独立 FFN 前向用例，DS 提供独立 MLA 投影和权重梯度用例，Qwen 提供连续 GMM1 输入梯度和权重梯度用例。每组用例按种子生成权重、输入和上游梯度，组内保持不变，不更新权重。

| 模型 | 主要计算路径 | 前向检查点 | 中间梯度 | 权重梯度 |
|---|---|---:|---:|---:|
| [simplified_dense](sdc_lab/models/simplified_dense.py) | 融合多头注意力（MHA）、多查询注意力（MQA）或显式 MHA，全连接 SwiGLU | 10 | 14 | 4 |
| [simplified_qwen](sdc_lab/models/simplified_qwen.py) | 分组查询注意力、MoE 路由、分组矩阵乘 | 10 | 15 | 5 |
| [simplified_ds](sdc_lab/models/simplified_ds.py) | 多头潜在注意力（MLA）、分组路由、共享专家和路由专家 | 16 | 20 | 10 |

三个模型在两处归一化反向传播中，都检查精度转换前的 FP32 分支梯度（`d_norm1_input_fp32`、`d_norm2_input_fp32`）和转换后、残差相加前的 BF16 分支梯度（`d_norm1_input`、`d_norm2_input`）。这些位置可以分别观察舍入或残差相加可能掩盖的差异。

`d_silu` 记录 SiLU 输出收到的 BF16 梯度，即门控乘法反传后、乘以 SiLU 导数前的梯度。Dense 检查全连接分支，两个 MoE 检查路由专家，DS 还用 `d_shared_silu` 单独检查共享专家。新增梯度会增加参考存储和逐步比较开销。

Qwen 和 DS 都检查路由专家的两个 BF16 梯度。`d_prob` 记录专家输出合并时传回给所选路由权重的梯度，形状为 `[tokens, topk]`。`d_swiglu` 记录第二次分组矩阵乘传回给 SwiGLU 输出的梯度，形状为 `[tokens × topk, expert_width]`。

Dense 和 Qwen 另检查旋转后的 `Q_rope`，DS 的 `Q` 已包含旋转分量。两个 MoE 模型在专家筛选前检查全部 FP32 `router_scores`，Qwen 取 Softmax 输出，DS 取加偏置前的 Sigmoid 输出。其余检查点使用 BF16。

`--model` 可选一个或多个模型，省略时默认使用 `simplified_qwen`。指定 `all` 时，程序在同一张卡上交替执行各模型的用例。

[预设用例集](cases/) 默认每组测量 30 秒，按计划执行一遍。下表按全部模型计算，时长不含初始化、建立参考、异常取证和组尾等待。

| `--suite` | 适用场景 | Dense | Qwen | DS | 合计 | 有效测量时间 |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | 日常筛查，覆盖历史异常、连续计算、结构变化和参数边界 | 18 | 18 | 18 | 54 组 | 27 分钟 |
| `rotation` 单轮 | 分轮巡检，每轮覆盖两个 MoE 模型各自的五参数两两组合 | 14 | 23 | 23 | 60 组 | 30 分钟 |
| `rotation` 全三轮 | 扩展完整 Block 的参数组合，覆盖全部 27 种常规长度、专家数、TopK 三元组合 | 42 | 69 | 69 | 180 组 | 90 分钟 |

`baseline` 前 24 组保留历史配置和连续计算路径，后 30 组扩展 Dense 的长度、宽度和结构，以及两个 MoE 模型的路由负载和参数组合。只选一个模型时共 18 组，有效测量 9 分钟。

`rotation` 三轮共 168 种不同配置。六组历史异常配置每轮执行一次，其余配置各执行一次。每轮都包含完整 Block、连续 FFN、连续 GMM 梯度和连续 MLA。三轮的 11 组连续计算配置互不重复，包含 `baseline` 中的 7 组。下表按 `--model all` 的轮内执行顺序编号。

| 轮次 | 完整 Block | Dense FFN | Qwen GMM | DS MLA | 冒烟步数 |
|---|---:|---|---|---|---:|
| 1 | 57 组 | 第 10 组 FP32 | 第 11 组 `gmm_dw` | 第 12 组 BF16 | 651 |
| 2 | 57 组 | 第 10 组 BF16 | 第 11 组 `gmm_dx` | 第 12 组 FP16 | 651 |
| 3 | 55 组 | 第 10 组 FP16 | 第 11 组 `gmm_dx`、第 23 组 `gmm_dw` | 第 12 组 FP16、第 24 组 BF16 | 741 |

需要在一轮内同时检查 GMM 输入梯度与权重梯度时，选择 `--round 3`。全三轮冒烟合计 2043 步。

使用 `--round 1`、`--round 2` 或 `--round 3` 选择单轮，省略时依次执行三轮。`--list-cases` 可以在没有 NPU 的环境中预览执行顺序和完整参数。

```bash
python3 main.py --model all --suite rotation --round 1 --list-cases
python3 main.py --model all --suite rotation --round 1 --device "$D"
```

要调整每组时长，使用 `--case-duration`，单位为秒。`--duration` 限制所有模型共享的有效测量总秒数，可能截断或重复计划。需要完整执行一遍预设用例集时，省略 `--duration`。

冒烟时，每个完整 Block 用例跑 3 步，每个连续计算用例跑 3 个完整窗口。全模型 `baseline` 为 54 组、1389 步，其中完整 Block 前反向 141 步、FFN 前向 480 步、MLA 投影与权重梯度 384 步、GMM 梯度 384 步。按模型统计，Dense 525 步，Qwen 432 步，DS 432 步。

### Dense 的连续 FFN 前向

`baseline` 中 Dense 第 2、4、6 组使用 `path=ffn`。其余 15 组执行完整 Block 的前反向。三个模型交替运行时，下表三组分别位于总计划第 4、10、16 组。每组分配 30 秒。

| Dense 序号 | Tokens | 隐藏维 H | Gate/Up 输出宽度 | 张量精度 | 种子 | 每窗投影次数 |
|---|---:|---:|---:|---|---:|---:|
| 2 | 1024 | 8192 | 32768 | FP16 | 2123 | 64 |
| 4 | 1536 | 3072 | 12288 | BF16 | 2124 | 64 |
| 6 | 2048 | 4096 | 16384 | FP32 | 2137 | 32 |

输入经 RMSNorm 归一化后固定。每窗连续执行多次 Gate/Up 投影，然后分批完成 SwiGLU、下投影和残差相加。每次独立对照同一个单步参考，逐元素检查原始 `gate_up`、`swiglu` 和 `out`，每批最多 8 次。三个输出任一不同都算该步异常，按原始执行顺序记录首次差异。FFN 只执行前向，单步表示一次完整 FFN。比较不同路径的异常时请分别统计，避免把不同计算量的单步混为一谈。

- 预设均采用 `unit`，Gate/Up 权重的正态分布标准差为 1。保留原始投影并将进入 SwiGLU 的两支各乘 0.5，降低半精度乘积溢出风险。对照配置 `scaled` 将权重标准差设为 1/√H，激活前不再缩放。下投影权重标准差均为 1/√(2H)。精度指张量类型，实际矩阵乘内部精度取决于运行环境。
- 可手动指定 `--seq-length` 为 512、1024、1536、2048、4096，`--hidden` 为 2048、3072、4096、8192，`--precision` 为 fp16、bf16、fp32，`--profile` 为 unit、scaled，`--window` 为 1、8、16、32、64。窗口为 1 时逐步计算和校验。按整窗三个输出的逻辑大小限制在 8 GiB 内，实际运行还需权重、参考和算子工作区。窗口结束时判断时长，末窗可能略超预算。

用同一组输入对比两种权重幅度和两种执行窗口时，可先做如下冒烟。

```bash
python3 main.py --model simplified_dense --path ffn --device "$D" \
    --seq-length 1024 --hidden 8192 --seed 2123 --precision fp16 \
    --profile scaled unit --window 1 64 --smoke
```

### Dense 的完整 Block

Dense 的 `baseline` 包含 15 组完整 Block。10 组使用融合 MHA 和 RMSNorm，其余 5 组如下。序号只统计 Dense，种子均为 2123。

| Dense 序号 | Tokens / FFN 宽度 | 注意力 | 两处归一化 |
|---|---|---|---|
| 9 | 127 / 6145 | 融合 MQA | RMSNorm |
| 15、16 | 512 / 6143、2048 / 6145 | 显式 MHA | RMSNorm |
| 17 | 128 / 6146 | 融合 MQA | LayerNorm |
| 18 | 2048 / 6142 | 融合 MHA | LayerNorm |

`rotation` 每轮都包含三种注意力和两种归一化。固定 513 tokens、FFN 宽度 6144、种子 2123 和 RMSNorm 后，第 1、2、3 轮分别执行融合 MHA、显式 MHA、融合 MQA。三轮合计涵盖注意力与归一化的六种搭配。

- 显式 MHA 分步计算 QKᵀ、缩放、因果掩码、Softmax 和与 V 的矩阵乘。在 FP32 分数上应用布尔掩码并计算 Softmax。注意力矩阵随序列长度平方增长，手动复测长序列时需留意显存。
- MQA 使用 16 个查询头和 1 个共享的键值头。初始化时保留原 Q 权重和 K、V 各自的第一个头，使同一长度、宽度和种子下的其余权重、输入和上游梯度保持一致。
- LayerNorm 在 FP32 下计算，不带可学习的缩放和偏置。所有组合都检查相同的 28 个位置。

### DS 的连续 MLA 投影与权重梯度

`baseline` 中 DS 第 4、6 组使用 `path=mla`，其余 16 组执行完整 Block。独立路径只执行 MLA 的 KV 压缩、归一化、上投影、RoPE 和压缩权重的反向传播，不涉及注意力核、Q 分支或专家路由。两组均为 8192 tokens，隐藏维度 12288，窗口长度 64。

| 全模型序号 | 精度 | KV 压缩权重幅度 | 种子 |
|---|---|---|---:|
| 12 | FP16 | `unit`，标准差 1 | 2123 |
| 18 | BF16 | `scaled`，标准差 1/√H | 2124 |

输入经 RMSNorm 后固定。每步投影到 576 维，其中 512 维经 RMSNorm 后扩展到 2048 维，另 64 维使用和 DS Block 相同的旋转位置编码。两支分别使用固定上游梯度，标准差均为 0.02。单步参考从两支输出自动求导至 KV 压缩权重。

窗口内先连续计算全部 KV 压缩投影，再为每次投影独立计算两支输出及其合并梯度，最后连续执行每步的 `Xᵀ @ d_kv_proj`，各步梯度互不累积。原始投影 `kv_proj`、上投影 `kv`、旋转分支 `k_rope`、合并梯度 `d_kv_proj` 和权重梯度 `dWkva` 均与单步参考逐次比较。每批读取最多 8 步的校验结果。窗口为 1 时直接使用逐步自动求导。

手动复测保留 `--path mla`，可选 `--seq-length` 为 1024、2048、4096、8192，`--hidden` 为 2048、4096、8192、12288，`--precision` 为 fp16、bf16，`--profile` 为 unit、scaled，`--window` 为 1、8、16、32、64。与完整 Block 的专家和投影秩参数分开使用。下例固定精度和种子，仅改变幅度。

```bash
python3 main.py --model simplified_ds --path mla --device "$D" \
    --seq-length 8192 --hidden 12288 --seed 2123 --precision fp16 \
    --profile unit scaled --window 64 --smoke
```

### Qwen 的连续 GMM1 反向计算

`baseline` 包含 16 组完整 Qwen Block。另两组使用 BF16、隐藏维度 2048、专家中间宽度 768、TopK 8，每窗连续计算 64 次目标梯度。

| 全模型序号 | Qwen 序号 | 路径 | Tokens | 专家数 | 种子 | 每个专家平均接收的 token 数 |
|---|---|---|---:|---:|---:|---:|
| 14 | 5 | `gmm_dx` | 512 | 128 | 2123 | 32 |
| 23 | 8 | `gmm_dw` | 2048 | 16 | 2124 | 1024 |

每窗重新计算注意力、路由及 token 重排。窗内共享重排结果和分组边界。每步独立执行第一组专家矩阵乘（GMM1）、SwiGLU、GMM2、专家合并和残差加法，反向求得该步自己的 `d_gmm1`。随后连续计算整窗的目标梯度，按步校验，每 8 步读取一次校验标志。单步参考通过自动求导计算，窗口之间不累积梯度。

- 每步检查 `gmm1`、`out`、`d_gmm1` 以及一个目标梯度。`gmm_dx` 检查 `d_permuted`，即重排后送入 GMM1 的激活梯度，形状为 `[tokens × topk, 2048]`。`gmm_dw` 按位检查 `dW1`，形状为 `[experts, 2048, 1536]`。
- 两条路径分别覆盖专家多、分组较小和专家少、分组较大的负载。每步只求目标分支的梯度。完整 Block 的 `dx` 是整层输入梯度，与 `d_permuted` 的位置不同。
- 手动复测支持 `--seq-length` 为 128、512、2048、4096，`--experts` 为 16、32、64、128，`--topk` 为 2、4、8，`--expert-width` 固定为 768，`--window` 为 1、8、16、32、64。窗口为 1 时逐步自动求导。预检限制单窗四个输出合计不超过 14 GiB，实际还需权重、参考、算子工作区等。设备显存不足时记录失败，缩小窗口后作为单独配置复测。

```bash
python3 main.py --model simplified_qwen --path gmm_dw --device "$D" \
    --seq-length 2048 --seed 2124 --experts 16 --topk 8 --expert-width 768 --window 64 --smoke
```

### Qwen 与 DS 的差异化配置

下表按各模型在 `baseline` 中的序号列出五组特殊配置，均使用 64 个路由专家、TopK 8、种子 2123。`rotation` 三轮合计包含这五组，每组出现一次。

| 模型 | 序号 | Tokens | 参数变化 |
|---|---:|---:|---|
| Qwen | 9 | 1856 | 采样较少专家负载超过 256 个 token 的情形 |
| Qwen | 10 | 2176 | 采样较多专家负载超过 256 个 token 的情形 |
| DS | 9 | 2048 | 共享专家宽度为 511 |
| DS | 10 | 2240 | MLA 的 KV 投影秩为 513，另保留 64 个旋转通道 |
| DS | 11 | 2304 | MLA 的 Q 投影秩为 1535 |

Qwen 使用自然路由，实际专家负载会随输入改变。DS 先按默认形状生成权重、输入和上游梯度，再调整相应投影。共享专家和路由专家的宽度独立设置。调整投影秩可能改变后续路由。

按模型分别统计常规长度（128、512、2048）下的完整 Block。专家数取 64、128、256，TopK 取 2、4、8。加入种子 2123 至 2125、路由专家宽度（Qwen 766 至 770，DS 510 至 514）后，共有 114 种两两组合。

| 用例集 | 长度、专家数、TopK 两两组合 | 五参数两两组合 | 长度、专家数、TopK 三元组合 |
|---|---:|---:|---:|
| `baseline` Qwen | 27/27 | 91/114 | 11/27 |
| `baseline` DS | 27/27 | 87/114 | 11/27 |
| `rotation` Qwen、DS 各自 | 每轮 27/27 | 每轮 114/114 | 三轮合计 27/27 |

以上只统计参数组合，不能直接推断芯片内部计算路径覆盖率或故障检出率。

### 历史异常配置优先执行

使用 `--model all` 时，`baseline` 和 `rotation` 的每一轮都优先执行以下六组配置。第 4、7 组仍执行 Dense 用例，保持三个模型交替运行。

| 轮内序号 | 模型 | Tokens | Seed | 参数 |
|---|---|---:|---:|---|
| 1 | Dense | 128 | 2123 | FFN 宽度 6144 |
| 2 | Qwen | 512 | 2123 | 128 专家，TopK 8，宽度 768 |
| 3 | DS | 2048 | 2124 | 256 专家，TopK 8，宽度 512 |
| 5 | Qwen | 512 | 2124 | 128 专家，TopK 8，宽度 768 |
| 6 | DS | 4096 | 2123 | 256 专家，TopK 8，宽度 512 |
| 8 | Qwen | 2048 | 2124 | 128 专家，TopK 8，宽度 768 |

每组 30 秒且无跳过时，前三组有效测量共 90 秒，前八组共 4 分钟。随后继续其余用例。单次未复现不能排除故障。选择部分模型或调整模型顺序时，以 `--list-cases` 为准。省略 `--suite` 的手动计划仍按原顺序运行。

### 复测指定配置

从异常报告中取出模型名、序列长度、种子和模型参数，省略 `--suite` 即可单独复测。下例对一个 Qwen 配置测量 60 秒。

```bash
python3 main.py --model simplified_qwen --device "$D" \
    --seq-length 512 --seed 2123 --experts 128 --topk 8 --expert-width 768 \
    --duration 60 --case-duration 60
```

手动指定参数时，默认总时长为 3600 秒，每组 60 秒。除路径选择外，数值和结构参数可以传入多个值，程序会生成所有组合。手动参数不能与 `--suite` 混用。

| 参数 | 适用模型 | 可选值 |
|---|---|---|
| `--seq-length` | 完整 Block | 128、512、2048、4096，Dense 另支持 127、129、511、513、2047、2049，Qwen 另支持 1856、2176，DS 另支持 2240、2304 |
| `--seed` | 全部 | 0 到 2⁶³−1，常规压测默认使用 2123 和 2124 |
| `--ffn-width` | Dense | 6142 至 6146 |
| `--attention` | Dense | `mha`（默认）、`mqa`、`explicit` |
| `--norm` | Dense | `rmsnorm`（默认）、`layernorm` |
| `--experts` | Qwen、DS | 64、128、256 |
| `--topk` | Qwen、DS | 2、4、8 |
| `--expert-width` | Qwen、DS | Qwen 为 766 至 770，DS 为 510 至 514，仅调整路由专家 |
| `--q-rank` | DS | 1535、1536（默认） |
| `--kv-rank` | DS | 512（默认）、513 |
| `--shared-width` | DS | 511、512（默认） |

下例复测 `baseline` 中 DS 的第 10 组（`--model all` 时为第 30 组）。需显式指定 `--kv-rank 513`，只指定长度会使用默认秩 512。

```bash
python3 main.py --model simplified_ds --device "$D" --seq-length 2240 --seed 2123 \
    --experts 64 --topk 8 --expert-width 512 --q-rank 1536 --kv-rank 513 --shared-width 512 --smoke
```

## 自比较如何判定异常

1. **建立参考。** 每组预热一次，再独立计算两次。所有检查点的值均有限且两次结果一致时，采用第一份结果。否则记一次参考异常，并计算第三次。若能找到两份完全一致且数值有限的结果，就采用其中一份作为参考。
2. **逐步比较。** 完整 Block 每步全量检查激活值、中间梯度和权重梯度。独立 FFN 每步检查三个前向输出，独立 MLA 检查三个前向输出和两个梯度，连续 GMM 检查两个前向输出和两个梯度。激活值和中间梯度精确比较，权重梯度按位比较。每组首次测量异常记录详细差异，后续异常继续统计，不追加复算。
3. **继续或停止。** 无法建立参考的用例会被跳过。默认继续执行后续用例，指定 `--stop-on-error` 可在首次参考异常完成判定或首次测量异常完成取证后停止。

### 读取单卡报告

默认报告保存在 `results/` 下，每次运行单独建目录。先看 `summary.json` 的 `status` 和分模型统计 `by_model`，再查 `events.jsonl` 中对应的用例。

`summary.json` 的 `args.models` 列出执行计划中的模型。单模型和多模型都按 `checkpoints[模型名][路径]` 读取检查点，例如 `checkpoints.simplified_qwen.block` 和 `checkpoints.simplified_qwen.gmm_dx`。完整 Block 的路径名为 `block`。手动运行时，未显式指定的长度和种子在参数中为 `null`，实际取值见 `plan.json`。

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
- **异常位置**可查 `DETAIL` 中的检查点、首个差异坐标、数据类型、期望值、实际值和异或值（BF16 和 FP16 为 4 位十六进制，FP32 为 8 位）。`CASE_DONE` 给出该组的异常步数、最长连续异常步数及检查点组合。每组只记录首次测量异常的 `MISMATCH` 事件，不能用事件条数代替异常步数。

## 离线横向比较

离线比较请使用同一提交生成的报告。比较时会检查全部模型参数，包括连续计算的路径、窗口和该路径的完整配置，以及完整 Block 的结构参数。模型代码变更会更新源码摘要，历史报告请用生成时的代码复核。

同一张卡如果每次都算出相同的错误结果，自比较可能通过。可以在相同环境下用相同的用例集分别压测基准卡和目标卡，再比较两次运行保存的输入和参考结果。比较过程只需要 Python 标准库，不占用 NPU。

将 `REF` 和 `TARGET` 分别设为已知正常卡和目标卡的**单次报告目录**。每个目录都要包含 `summary.json`、`plan.json` 和 `digests.jsonl`。`--target` 后可传多个目录。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${TARGET:?}" --output results
```

- 双方必须独立完成自比较并得到 `PASS`，至少跑完一遍完整计划。默认保存每组输入、权重和参考检查点的 SHA-256 摘要。使用 `--no-digest` 或仅执行 `--check-env` 的报告无法比较。
- 设备型号、架构、Python、PyTorch、torch_npu、CANN、驱动版本和模型源码必须一致。用例集、模型、轮次、全部参数和各配置执行次数也必须一致。允许执行顺序、设备编号、时长和步数不同。
- 两侧报告都必须包含字符串 `args.label`。未指定 `--label` 时写入空字符串，两张卡的标签可以不同。`summary.json` 中的 `checkpoints` 必须列出计划中的全部模型和路径，检查点名称须与模型定义一致，不能缺失、重复或多出。
- 缺少上述字段、检查点不完整，或运行环境版本为空、为 `unknown` 时，该报告的比较结果为 `INCONCLUSIVE`。无法获取 torch_npu 版本时，自比较仍可运行，报告中的 `env.torch_npu` 为 `null`。
- 容器内需能读取宿主机驱动的 `version.info`。默认目录为 `/usr/local/Ascend/driver`，也可通过 `ASCEND_DRIVER_HOME` 指定。缺失时横向比较会返回 `INCONCLUSIVE`。检查点变更后请用同一份模型代码重新采集两侧报告。
- 每组先比较输入和权重，只有一致时才比较参考输出。摘要可定位到具体张量，无法还原差异元素的坐标。

比较结果单独写入 `results/compare_<UTC时间>/summary.json`。查看 `targets` 中每张目标卡的状态及 `cases` 中的差异键 `keys`。

一次比较多个目标时，程序按 `MISMATCH` > `INPUT_MISMATCH` > `INCONCLUSIVE` > `INCOMPATIBLE` > `PASS` 的优先级确定整体状态，并按下表返回对应退出码。例如，一个目标为 `MISMATCH`，另一个为 `INCONCLUSIVE` 时，整体状态为 `MISMATCH`，退出码为 2。

| 状态 | 退出码 | 含义 |
|---|---:|---|
| `PASS` | 0 | 全部用例的输入和参考输出均一致 |
| `INPUT_MISMATCH` | 2 | 输入或权重不同，该组跳过输出判定 |
| `MISMATCH` | 2 | 输入相同，参考输出存在差异 |
| `INCOMPATIBLE` | 3 | 环境、用例计划或重复次数不同，不做部分比较 |
| `INCONCLUSIVE` | 3 | 自比较未通过、用例未跑全或报告缺少必要信息 |

两张卡产生相同的稳定错误时，两种检查都可能通过。观察到差异时，应结合运行环境和复测结果判断原因，单次差异无法直接定位到具体硬件单元。

# MindCluster-AscendNPUBurn-ModelStress 代跑任务单

[GitHub](https://github.com/Destiny-LB/MindCluster-AscendNPUBurn-ModelStress) 是主仓库，[GitCode](https://gitcode.com/qq_18720559/MindCluster-AscendNPUBurn-ModelStress) 是镜像。可从任一仓库获取代码。复现实验时核对提交哈希，代码变更提交到 GitHub。本项目独立运行，唯一入口为 `main.py`。保留目标机已有的项目和运行环境。

你是目标机上的执行 Agent。用户要在已有的昇腾 PyTorch 容器内，用指定的 Ascend 910B2C 故障卡运行单卡模型级自比较。请直接执行用户委托的阶段，保存证据，给出简短中文结论。不要只复述本文。用户指定的卡、容器、时长和停止条件优先。

## 先定位代码

可选模型为 `simplified_dense`（全连接 Transformer）、`simplified_ds`（DeepSeek 系列）和 `simplified_qwen`。若用户只要求开发或审查，不启动压测。执行实验时在宿主机仓库根目录用 `git rev-parse HEAD` 记录提交，用 `git status --short` 确认是否有本地更改。不要覆盖未提交内容。若拿到的是源码包，则记录来源。私有仓库使用目标机获授权的 Git 身份，不在日志或命令中嵌入令牌。

## 先确定容器和卡

1. 复用已有的 NPU 容器、CANN 初始化方式和支持 torch_npu 的 Python 解释器。查本机已有运行记录、`docker ps`、设备映射和 `npu-smi info`。只读核对容器的设备和挂载信息，避免导出含密钥的完整环境。
2. 确认宿主机物理卡号、容器可见设备、`ASCEND_VISIBLE_DEVICES`、`ASCEND_RT_VISIBLE_DEVICES` 与 torch_npu 逻辑编号的对应关系。`--device` 只接受容器内逻辑编号。`--label` 仅用于记录物理卡。不得猜测目标为 0 号卡。若目标不唯一或正在跑其他任务，先报告缺失信息或占用情况，不替换目标卡、不终止其他任务。
3. 部署时复制 `main.py` 文件以及 `sdc_lab/` 和 `cases/` 两个完整目录。优先用已有宿主机挂载目录。否则在宿主机进入仓库根目录，设 `C` 为确认的容器名，执行下列命令并记住 `WORK` 和 `OUT` 的值。

```bash
WORK=$(docker exec "${C:?}" mktemp -d /tmp/modelstress.XXXXXXXX)
OUT=$(mktemp -d "$PWD/npu-sdc-results.XXXXXXXX")
printf 'container_work=%s host_output=%s\n' "$WORK" "$OUT"
docker cp main.py "$C:$WORK/main.py"
docker cp sdc_lab "$C:$WORK/sdc_lab"
docker cp cases "$C:$WORK/cases"
```

在容器内进入含 main.py 的目录，加载已有 CANN 环境。无需联网、安装包或下载权重。不要改驱动、改镜像、注入故障或修改比较规则。用例库在 910B4 上做过前反向自比较验证，910B2C 的兼容性以本次实测为准。

## 横向比较任务

用户要求横向比较时，只使用用户指定的正常卡报告作为基准。不要自动选卡、投票或收集远端报告。设 REF 为基准报告目录，targets 数组存放每个目标的具体报告目录。不要把 --check-env 的输出或包含多个运行的父目录传给比较命令。该操作在 CPU 上即可完成。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${targets[@]}" --output "${RESULTS:-./results}"
```

- 新的自比较默认保存 digests.jsonl，四线程异步采集全量输入和参考输出。取回报告时保持 summary.json、plan.json、digests.jsonl 和 events.jsonl 在原目录。采集前确认容器内能读取宿主机的驱动版本文件（默认 /usr/local/Ascend/driver/version.info，也可通过 ASCEND_DRIVER_HOME 指定目录）。核对 digests.cases、digests.collection_s 和 digests.wait_s。仅当用户明确要求关闭摘要时传 --no-digest。
- 仅使用已自比较 PASS 且完整的报告。环境、模型源码、套件、轮次、各模型完整参数与重复次数必须匹配，执行顺序和步数可以不同。核对 summary.json 中的 args.label（允许空字符串）以及 checkpoints 的模型、路径和检查点清单。缺少摘要、字段不完整或版本未知时报告具体缺项，禁止改写元数据来通过比较。
- 读取独立的 compare_*/summary.json，逐目标列出标签、目录、状态和 compared_cases。MISMATCH 或 INPUT_MISMATCH（2）应逐组列出参数、双方用例编号和 keys。INCOMPATIBLE 或 INCONCLUSIVE（3）附缺失、多出项或错误原因。仅全部匹配时返回 PASS（0）。检查原始报告的自比较结论，不能把横向不一致直接认定为硬件故障。

## 运行模型压测

在容器内的 Bash 中设定逻辑编号 D、物理卡标记 P、Python 解释器 PY。记录每次命令、Report 路径、退出码和最终状态。一张卡上顺序执行，使用同一个入口调度多个模型。不得并发占用同一张卡。

- 使用 `--model all` 时，`baseline` 及 `rotation` 每轮的第 1、2、3、5、6、8 组是历史异常配置，完整参数见 README。未指定套件且要求复测历史配置时，使用 `selection=(--suite baseline)`。前八组还包含两组 Dense 用例，默认继续完成受托计划。按实际完成情况报告各组参数、测量步数、异常步数和首错检查点，注明跳过或截短的组。
- 综合筛查用 `--model all --suite baseline`，分轮巡检用 `rotation`。手动压测按下方示例指定参数。基准数据仅来自 910B4，目标机必须先验证。
- 以下示例使用三个模型的 baseline。按委托范围设置 models 和 selection 数组。仅测一个模型时，例如 `models=(simplified_ds)`。全量轮换使用 `selection=(--suite rotation)`。指定轮次用 `selection=(--suite rotation --round 2)`。轮号仅支持 1、2、3。每轮都包含三个模型。跨进程巡检时记录已完成的轮号，按 1、2、3 循环显式指定。省略 `--round` 会执行全部三轮。
- 运行指定套件时不要追加手动参数。如果缺少 cases 文件，先检查部署副本。不要通过删除套件参数或跳过不支持的配置获取 PASS。

```bash
export OMP_NUM_THREADS=2
models=(all)
selection=(--suite baseline)
probe=("${PY:-python3}" -u main.py --model "${models[@]}" --device "${D:?}" --label "physical-${P:?}" --output "${RESULTS:-./results}")
"${probe[@]}" "${selection[@]}" --list-cases
"${probe[@]}" "${selection[@]}" --check-env
```

确认计划与委托一致，且环境检查退出码为 0、状态为 ENV_OK。若只要求环境检查，在此结束。检查接口存在不能替代实际前反向验证。需冒烟时运行同一计划。

```bash
"${probe[@]}" "${selection[@]}" --smoke
```

核对 `summary.json`，冒烟通过应满足 PASS、total_errors=0、skipped_cases=0、cases=planned_cases、steps 为计划中每组 3×window 之和（无 window 时按 1），从 args.models 读取模型列表，按 checkpoints[模型名][路径] 核对检查点（完整 Block 的路径名为 block），逐模型核对 by_model。全模型 baseline 共 54 组，每个模型各 18 组。前 24 组为核心用例，后 30 组为扩展用例。完整 rotation 共 180 组。每轮 60 组（Dense 14、Qwen 23、DS 23），第 1、2、3 轮冒烟分别完成 651、651、741 步，三轮合计 2043 步。全模型 baseline 冒烟 1389 步（Dense 525、Qwen 432、DS 432）。完整 Block 检查点数 Dense 28、DS 46、Qwen 30。两个 MoE 模型均检查路由权重梯度 `d_prob` 与路由专家的 `d_swiglu`。三模型的 `d_norm1_input_fp32`、`d_norm2_input_fp32` 和两个 MoE 模型的 `router_scores` 为 FP32，完整 Block 其余为 BF16。检查两处归一化输入梯度时区分精度转换前后的分支。SiLU 输出梯度 `d_silu` 与 DS 共享专家的 `d_shared_silu` 单独统计。冒烟或环境验证中止时保留证据，未经委托不升级到正式压测。

全模型 baseline 第 4、10、16 组为 Dense 独立 FFN 前向，分别检查 FP16、BF16、FP32 的 gate_up、swiglu、out。第 12、18 组为 DS 独立 MLA，分别使用 FP16 unit 和 BF16 scaled，均为 8192 tokens、hidden 12288、window 64。核对 kv_proj、kv、k_rope、d_kv_proj、dWkva 五项。第 14、23 组为 Qwen 的 gmm_dx（512 tokens、128 专家）和 gmm_dw（2048 tokens、16 专家），均为 BF16、TopK 8、专家宽度 768、窗口 64。两者都检查 gmm1、out、d_gmm1，第四项分别是 d_permuted 和 dW1。d_permuted 是 GMM1 输入梯度，与整层 dx 分开记录。

每步对应一次 FFN 前向、一次 MLA 投影及权重梯度或一次 GMM 目标梯度计算，冒烟每组 3 个窗口。报告时列出 path、该组全部模型参数、window、seed、case_steps、case_errors、首个差异及参考状态，分别统计 FFN、MLA、gmm_dx、gmm_dw 和完整 Block。全模型 rotation 每轮第 10 至 12 组依次为 FFN、GMM、MLA，GMM 第 1 轮为 `gmm_dw`，第 2、3 轮为 `gmm_dx`。第 3 轮第 23、24 组另有 `gmm_dw` 和 MLA。省略套件和路径的手动默认计划仅运行完整 Block。若两卡均 PASS，可用横向比较检查稳定差异。

用户要求按用例库正式压测一遍时，冒烟通过后运行下列命令。`baseline` 默认每组 30 秒，全模型有效测量 27 分钟，单模型 9 分钟。`rotation` 默认每组 30 秒，全模型单轮有效测量 30 分钟，完整三轮 90 分钟。只有用户另行指定单组时长时才追加 `--case-duration`。不要自动附加总时长。若明确指定总时长，追加 `--duration`，所有模型共享预算，可能截断最后一组或重复执行计划。核对实际完成的用例，不能将截短的测量描述为完整覆盖。

```bash
"${probe[@]}" "${selection[@]}"
```

手动模式将 selection 换成手动参数。原单模型矩阵例为 `selection=(--seq-length 128 512 2048 4096 --seed 2123 2124)`。按上文检查环境、冒烟。手动正式压测默认总时长 3600 秒，每组 60 秒。独立路径按 plan.json 还原 --path ffn 或 --path mla，以及 --hidden、--precision、--profile、--window、--seq-length 和 --seed，不混用完整 Block 参数。Qwen 连续梯度复测按计划传 --path gmm_dx 或 --path gmm_dw，附 --seq-length、--seed、--experts、--topk、--expert-width 和 --window。完整 Block 中 Dense 可传 --ffn-width、--attention、--norm，复测时按 plan.json 保留这三个参数。MoE 可传 --experts、--topk、--expert-width。Qwen 的额外长度为 1856、2176，DS 为 2240、2304。DS 完整 Block 复测时还要按 plan.json 传 --q-rank、--kv-rank、--shared-width，避免用默认结构代替原用例。取值见 README。每次修改 models 后重新构造 probe。

有效测量时间不含初始化、参考建立和首次测量异常的取证时间。日志时间用 UTC。每组只在首次测量异常时详细取证，之后继续逐步全量比较并累计统计，不追加复算。用户要求首错即停时加 `--stop-on-error`。若超时、被中断或仍显示 RUNNING，按未完成处理。

## 异常处理

- 预热后比较 A 和 B 的全部检查点。出现差异或非有限值时只追加一次 C。保留 REFERENCE_MISMATCH、NONFINITE_REFERENCE、DETAIL 和 REFERENCE_ARBITRATION。报告仲裁选择的完整参考对（AC、BC 或无），不能把 A 当成已知正确值。
- 两份有限结果完全一致即可继续测量。仲裁恢复仍计一次参考异常。没有有效参考时程序记录 CASE_SKIPPED 并默认继续下一组，允许同一冒烟计划执行完。不要从外部重试至通过。指定测量时长时若整轮均无法测量，程序记录 NO_MEASURABLE_CASES 并结束。
- `MISMATCH`（2）可能来自参考异常经仲裁恢复，也可能来自测量差异。后者须保留每组首次 MISMATCH、对应 DETAIL 及 CASE_DONE。`UNSTABLE_REFERENCE`（3）表示未能建立有效参考。两种退出码都要取回结果，不要因 shell 遇到非零退出码而遗漏报告。冒烟出现异常时不自动升级到长测。
- 单遍计划按 cases + skipped_cases 对照 planned_cases。分别列出已测、参考不稳定跳过和未完成的用例。检查 skipped_cases，即使最终状态是其他提前终止原因也要报告已跳过的用例。
- `RUNTIME_ERROR` 或无报告时检查 stderr、error.log、CANN 加载情况、设备可见性和实际报错的算子。若仅为 shell 未加载原环境，修正后重试并保留两次记录。不要静默跳过算子、降低精度或修改模型来获得 PASS。
- 单次差异不能直接证明某个硬件单元故障。PASS 只表示测试窗口内未观察到不一致。同卡自比较可能漏掉稳定重复的错误。

## 交付

成功或异常都要取回结果。若使用容器临时目录且按默认路径输出，回到宿主机执行 `docker cp "$C:$WORK/results/." "$OUT/"`。核对宿主机可读的 plan.json、summary.json、events.jsonl 和可能存在的 error.log。保留原始证据，不向公共仓库上传日志。

向用户汇报以下内容，未执行的阶段明确标记。

- 代码提交、模型名、目标卡及物理到逻辑映射、容器、运行环境、阶段状态。
- 实际有效时长、完成组数、跳过组数 skipped_cases、参考异常组次 reference_errors、测量步数 steps、测量异常迭代数 errors、异常总数 total_errors（参考异常组次加测量异常迭代数）。区分冒烟与正式压测。
- 若有异常，给出首次异常时间、模型、round、slot、cycle、Tokens、Dense 完整 Block 的 FFN 宽度、attention 和 norm 或 MoE 的专家数、TopK 与路由专家宽度（expert_width）、DS 的 q_rank、kv_rank、shared_width、Seed、Step、检查点、检查点数据类型、原值与实际值、异或值。区分参考阶段的 DETAIL（pair=AB）和测量阶段的 DETAIL（带 case_step）。后续测量异常只统计，不推断其具体坐标或位差。
- 逐组读取 CASE_DONE 的 case_errors、case_error_rate、max_error_streak、checkpoint_errors 和 error_signatures。不要按 MISMATCH 日志条数计算异常步数，也不要把各检查点的次数相加作为异常步数。未完成时可用最近的 PROGRESS 报告阶段统计，注明采集时点。
- 根据 error_signatures 中每组 keys 对应的 count 统计共现。DS 重点分开统计 `d_swiglu`、`d_gmm1`、`dW1` 的共现及各自独立出现次数，另列共享专家和 MLA 路径。按每个 CASE_DONE 的 case_errors 与 case_steps 计算异常比例。只用测量异常计算异常率，未测用例不计算。相同种子在两个模型上不代表同一组权重和输入。
- 结果在宿主机的绝对路径。如受阻，附关键报错与仍缺的信息。

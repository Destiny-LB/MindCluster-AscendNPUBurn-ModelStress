# MindCluster-AscendNPUBurn-ModelStress 代跑任务单

[GitHub](https://github.com/Destiny-LB/MindCluster-AscendNPUBurn-ModelStress) 是主仓库，[GitCode](https://gitcode.com/qq_18720559/MindCluster-AscendNPUBurn-ModelStress) 是镜像。可从任一仓库获取代码。复现实验时核对提交哈希，代码变更提交到 GitHub。本项目独立运行，唯一入口为 `main.py`。保留目标机已有的项目和运行环境。

你是目标机上的执行 Agent。用户委托单卡模型级自比较时，在已有的昇腾 PyTorch 容器内使用指定设备。请直接执行用户委托的阶段，保存证据，给出简短中文结论。不要只复述本文。用户指定的卡、容器、时长和停止条件优先。

## 先定位代码

项目运行固定权重的模型综合压测，模型为 `dense`、`mla_moe` 和 `hybrid_moe`。三个模型均可执行完整模型或核心层计算。若用户只要求开发或审查，不启动压测。执行实验时在宿主机仓库根目录用 `git rev-parse HEAD` 记录提交，用 `git status --short` 确认是否有本地更改。不要覆盖未提交内容。若拿到的是源码包，则记录来源。私有仓库使用目标机获授权的 Git 身份，不在日志或命令中嵌入令牌。

## 先确定容器和卡

1. 复用已有的 NPU 容器、CANN 初始化方式和支持 torch_npu 的 Python 解释器。查本机已有运行记录、`docker ps`、设备映射和 `npu-smi info`。只读核对容器的设备和挂载信息，避免导出含密钥的完整环境。
2. 确认宿主机物理卡号、容器可见设备、`ASCEND_VISIBLE_DEVICES`、`ASCEND_RT_VISIBLE_DEVICES` 与 torch_npu 逻辑编号的对应关系。`--device` 只接受容器内逻辑编号。`--label` 仅用于记录物理卡。不得猜测目标为 0 号卡。若目标不唯一或正在跑其他任务，先报告缺失信息或占用情况，不替换目标卡、不终止其他任务。
3. 部署时复制 `main.py` 文件和完整的 `sdc_lab/` 目录。优先用已有宿主机挂载目录。否则在宿主机进入仓库根目录，设 `C` 为确认的容器名，执行下列命令并记住 `WORK` 和 `OUT` 的值。

```bash
WORK=$(docker exec "${C:?}" mktemp -d /tmp/modelstress.XXXXXXXX)
OUT=$(mktemp -d "$PWD/npu-sdc-results.XXXXXXXX")
printf 'container_work=%s host_output=%s\n' "$WORK" "$OUT"
docker cp main.py "$C:$WORK/main.py"
docker cp sdc_lab "$C:$WORK/sdc_lab"
```

在容器内进入含 main.py 的目录，加载已有 CANN 环境。无需联网、安装包或下载权重。不要改驱动、改镜像、注入故障或修改比较规则。

## 横向比较任务

用户要求横向比较时，只使用用户指定的正常卡报告作为基准。不要自动选卡、投票或收集远端报告。设 REF 为基准报告目录，targets 数组存放每个目标的具体报告目录。不要把 --check-env 的输出或包含多个运行的父目录传给比较命令。该操作在 CPU 上即可完成。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${targets[@]}" --output "${RESULTS:-./results}"
```

- 自比较默认保存 digests.jsonl，四线程异步采集全量输入和参考输出。取回报告时保持 summary.json、plan.json、digests.jsonl 和 events.jsonl 在原目录。采集前确认容器内能读取宿主机的驱动版本文件（默认 /usr/local/Ascend/driver/version.info，也可通过 ASCEND_DRIVER_HOME 指定目录）。核对 digests.cases、digests.collection_s 和 digests.wait_s。仅当用户明确要求关闭摘要时传 --no-digest。
- 仅使用已自比较 PASS 且完整的报告。环境、模型源码、所选模型、完整参数与重复次数必须匹配，执行顺序和步数可以不同。缺少摘要或版本信息时报告具体缺项，禁止改写元数据来通过比较。
- 读取独立的 compare_*/summary.json，逐目标列出标签、目录、状态和 compared_cases。MISMATCH 或 INPUT_MISMATCH（2）应逐组列出参数、双方用例编号和 keys。INCOMPATIBLE 或 INCONCLUSIVE（3）附缺失、多出项或错误原因。仅全部匹配时返回 PASS（0）。检查原始报告的自比较结论，不能把横向不一致直接认定为硬件故障。

## 运行综合压测

确认容器逻辑编号 D 和物理卡标记 P，按委托选择模型。同一张卡上顺序执行各组，记录命令、报告路径、退出码和最终状态。默认执行全部模型的 Full 和三种 Core 输入。下例预览默认冒烟计划并检查环境。

```bash
probe=("${PY:-python3}" -u main.py --device "${D:?}" --label "physical-${P:?}" --output "${RESULTS:-./results}")
"${probe[@]}" --smoke --list-cases
"${probe[@]}" --check-env
```

用户只要求完整模型时在 probe 中加 `--scope full`，只要求核心层时加 `--scope core`（默认仅 RU）。默认每个模型和参数组合按 Full、RU、CS、OU 的顺序执行。可用 `--layers` 指定总层数，Hybrid 必须为正偶数。核心层的激活和上游梯度可以用 `--x-seed`、`--dy-seed` 单独控制，或分别用 `--x-file`、`--dy-file` 提供浮点 .npy 数组。指定任一输入时，三种 Core 输入替换为一组 custom。文件须对容器可读，冒烟和正式均显式传入与文件行数相同的 `--seq-length`，列数为 2048。计划预览不读取文件。

仅在已委托冒烟且环境检查通过后执行 `"${probe[@]}" --smoke`。默认三模型冒烟 12 组 36 步，单范围为 3 组 9 步。默认层数下检查点数 full 依次为 36、53、90，core 为 27、44、81。冒烟通过应满足 PASS、total_errors=0、skipped_cases=0、cases=planned_cases、steps=3×cases，并核对 by_model、by_scope 和 by_variant。查看按模型名和范围索引的 `args.training` 与 `checkpoints`，核对 `READY` 的参数量、参考字节数及 `CASE_DONE` 的吞吐。仅 full 产生参考损失。不得把 CPU 小图或环境检查通过当作实机通过。

用户委托正式压测时先核对 `"${probe[@]}" --list-cases`，冒烟通过后运行 `"${probe[@]}"`。默认每个用例有效测量 60 秒。用户另行指定单用例时长时，在正式命令追加 `--case-duration` 和正整数秒数。冒烟和环境检查不传时长。用户指定模型时追加 `--model` 和所选模型名，其他参数见 README。

默认正式计划三种模型、两个种子，每个组合各四组，共 24 组，按计划执行一遍，有效压测约 24 分钟。每组独立计时，初始化、预热、参考建立、首错取证、进度日志写入与组末摘要等待另计。记录实际耗时 wall_s 和有效时间 measured_s。按 CASE_DONE 的 elapsed_s 核对各组时长，末步会完整校验。若出现 PARTIAL_PLAN，列出未测组，同时检查已完成组的异常。日志时间用 UTC。每组只在首次测量异常时详细取证，之后继续逐步全量比较并累计统计，不追加复算。用户要求首错即停时加 `--stop-on-error`。若超时、被中断或仍显示 RUNNING，按未完成处理。

## 异常处理

- 预热后比较 A 和 B 的全部检查点。出现差异或非有限值时只追加一次 C。保留 REFERENCE_MISMATCH、NONFINITE_REFERENCE、DETAIL 和 REFERENCE_ARBITRATION。报告仲裁选择的完整参考对（AC、BC 或无），不能把 A 当成已知正确值。
- 两份有限结果完全一致即可继续测量。仲裁恢复仍计一次参考异常。没有有效参考时程序记录 CASE_SKIPPED 并默认继续下一组，允许同一冒烟计划执行完。不要从外部重试至通过。缺少有效 Full 尺度时，CS、OU 记录 MISSING_FULL_SCALES 并跳过，RU 仍可测量。若整轮均无法测量，程序记录 NO_MEASURABLE_CASES 并结束。
- `MISMATCH`（2）可能来自参考异常经仲裁恢复，也可能来自测量差异。后者须保留每组首次 MISMATCH、对应 DETAIL 及 CASE_DONE。当前代码不生成 RECHECK。`UNSTABLE_REFERENCE`（3）表示未能建立有效参考。两种退出码都要取回结果，不要因 shell 遇到非零退出码而遗漏报告。冒烟出现异常时不自动升级到长测。
- 单遍计划按 cases + skipped_cases 对照 planned_cases。分别列出已测、参考不稳定跳过和未完成的用例。检查 skipped_cases，即使最终状态是其他提前终止原因也要报告已跳过的用例。
- `RUNTIME_ERROR` 或无报告时检查 stderr、error.log、CANN 加载情况、设备可见性和实际报错的算子。若仅为 shell 未加载原环境，修正后重试并保留两次记录。不要静默跳过算子、降低精度或修改模型来获得 PASS。
- 单次差异不能直接证明某个硬件单元故障。PASS 只表示测试窗口内未观察到不一致。同卡自比较可能漏掉稳定重复的错误。

## 交付

成功或异常都要取回结果。若使用容器临时目录且按默认路径输出，回到宿主机执行 `docker cp "$C:$WORK/results/." "$OUT/"`。核对宿主机可读的 plan.json、summary.json、events.jsonl 和可能存在的 error.log。保留原始证据，不向公共仓库上传日志。

向用户汇报以下内容，未执行的阶段明确标记。

- 代码提交、模型名、计算范围、层数、核心层输入来源、目标卡及物理到逻辑映射、容器、运行环境、阶段状态。
- 实际有效时长、完成组数、跳过组数 skipped_cases、参考异常组次 reference_errors、测量步数 steps、测量异常迭代数 errors、异常总数 total_errors（参考异常组次加测量异常迭代数）。区分冒烟与正式压测。
- 若有异常，给出首次异常时间、模型、case、cycle、Tokens、FFN 宽度或专家数、TopK 与路由专家宽度（expert_width）、Seed、Step、检查点、检查点数据类型、原值与实际值、异或值。区分参考阶段的 DETAIL（pair=AB）和测量阶段的 DETAIL（带 case_step）。后续测量异常只统计，不推断其具体坐标、位差或复算结果。
- 逐组读取 CASE_DONE 的 case_errors、case_error_rate、max_error_streak、checkpoint_errors 和 error_signatures。不要按 MISMATCH 日志条数计算异常步数，也不要把各检查点的次数相加作为异常步数。未完成时可用最近的 PROGRESS 报告阶段统计，注明采集时点。
- 根据 error_signatures 中每组 keys 对应的 count 统计共现。对 MoE 列出路由专家、共享专家和注意力路径的异常，Hybrid-MoE 区分线性层与稀疏层。按每个 CASE_DONE 的 case_errors 与 case_steps 计算异常比例。只用测量异常计算异常率，未测用例不计算。相同种子在两个模型上不代表同一组权重和输入。
- 结果在宿主机的绝对路径。如受阻，附关键报错与仍缺的信息。

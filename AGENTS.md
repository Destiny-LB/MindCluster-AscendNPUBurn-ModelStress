# MindCluster-AscendNPUBurn-ModelStress-Patch 代跑任务单

实验仓库为 [qq_18720559/MindCluster-AscendNPUBurn-ModelStress-Patch](https://gitcode.com/qq_18720559/MindCluster-AscendNPUBurn-ModelStress-Patch)。这是面向 [Ascend/MindCluster-AscendNPUBurn](https://gitcode.com/Ascend/MindCluster-AscendNPUBurn) 的模型级压测补丁，当前独立运行。请在实验仓库执行以下任务，保留目标机已有的上游项目和算子压测环境。

你是目标机上的执行 Agent。用户要在已有算子级 SDC 压测容器内，用指定的 Ascend 910B2C 故障卡运行单卡模型级自比较。请直接执行用户委托的阶段，保存证据，给出简短中文结论。不要只复述本文。用户指定的卡、容器、时长和停止条件优先。

## 先定位代码

可选模型为 `simplified_dense`（全连接 Transformer）、`simplified_ds3`（DeepSeek-V3）和 `simplified_qwen3`。若用户只要求开发或审查，不启动压测。执行实验时在宿主机仓库根目录用 `git rev-parse HEAD` 记录提交，用 `git status --short` 确认是否有本地更改。不要覆盖未提交内容。若拿到的是源码包，则记录来源。此项目独立运行，不修改 Ascend NPU-Burn。私有仓库使用目标机获授权的 Git 身份，不在日志或命令中嵌入令牌。

## 先确定容器和卡

1. 复用此前 Ascend NPU-Burn 的容器、CANN 初始化方式和 Python 解释器。查本机已有运行记录、`docker ps`、设备映射和 `npu-smi info`。只读核对容器的设备和挂载信息，避免导出含密钥的完整环境。
2. 确认宿主机物理卡号、容器可见设备、`ASCEND_VISIBLE_DEVICES`、`ASCEND_RT_VISIBLE_DEVICES` 与 torch_npu 逻辑编号的对应关系。`--device` 只接受容器内逻辑编号。`--label` 仅用于记录物理卡。不得猜测目标为 0 号卡。若目标不唯一或正在跑其他任务，先报告缺失信息或占用情况，不替换目标卡、不终止其他任务。
3. 部署时复制 `main.py`、`burn_models.py` 和整个 `sdc_lab/`。优先用已有宿主机挂载目录。否则在宿主机进入仓库根目录，设 `C` 为确认的容器名，执行下列命令并记住 `WORK` 和 `OUT` 的值。

```bash
WORK=$(docker exec "${C:?}" mktemp -d /tmp/ascendnpuburn-modelstress.XXXXXXXX)
OUT=$(mktemp -d "$PWD/npu-sdc-results.XXXXXXXX")
printf 'container_work=%s host_output=%s\n' "$WORK" "$OUT"
docker cp main.py "$C:$WORK/main.py"
docker cp burn_models.py "$C:$WORK/burn_models.py"
docker cp sdc_lab "$C:$WORK/sdc_lab"
```

在容器内进入含 main.py 的目录，加载已有 CANN 环境。无需联网、安装包或下载权重。不要改驱动、改镜像、注入故障或修改比较规则。原模型在 910B4 上做过功能验证，910B2C 的兼容性以本次实测为准。

## 选择执行入口

用户指定 NPU-Burn 原生调度时，按下方原生流程运行。只要求独立测试时，沿用独立流程。使用算子压测容器不代表其中一定已安装 NPU-Burn。不要在同一卡上并发运行两个入口。

### 原生流程

确认已安装上游 wheel，或把 `--burn-root` 指向包含 npu_burn.py 的已构建包目录。核对逻辑设备 D、模型名 MODEL，使用原算子压测的 Python 环境。使用原生流程时不再重复执行独立入口。以下为单模型示例。

```bash
native=("${PY:-python3}" -u burn_models.py --device "${D:?}" --model "${MODEL:?}" --output "${RESULTS:-./results}")
"${native[@]}" --smoke --seq-length 128 512 2048 4096 --seed 2123 2124
```

冒烟通过且用户要求正式压测时，运行 `"${native[@]}" --case-duration "${CASE_SECONDS:-60}"`。默认一轮 8 组，每组测量 60 秒。若用户要求按总时长循环，使用下方独立流程，若同时指定原生调度则先确认轮次。原生入口参数及输出见 README。拷回整个 burn-* 目录，核对 output/report 中的结果表、耗时表和 models 下每个模型的 JSON。记录上游日志路径。检查异常时以进程退出码、错误表和 JSON 为准。

### 独立流程

以下命令在容器内的 Bash 执行。按用户指定的模型设置 `MODEL`，例如 `MODEL=simplified_ds3`。若要对比两个模型，在同一设备上顺序执行，分别重新构建 probe 数组。设 `D` 为已核实的逻辑编号，`P` 为物理卡标识，`PY` 可选指定解释器。输出默认在当前目录的 results 下，也可指定已挂载的可写目录。记录每次打印的 Report 路径、退出码和最终状态。每次调用单独建目录。

```bash
export OMP_NUM_THREADS=2
probe=("${PY:-python3}" -u main.py --model "${MODEL:?}" --device "${D:?}" --label "910B2C-physical-${P:?}" --output "${RESULTS:-./results}")
"${probe[@]}" --check-env
```

仅当退出码为 0 且状态为 `ENV_OK` 才继续。环境检查仅确认设备和接口存在。下一步实际执行前反向、参考稳定性验证和自比较。核对报告的 model 及 checkpoints，Dense 有 22 个检查点，DS3 有 39 个，Qwen3 有 21 个。

```bash
"${probe[@]}" --smoke --seq-length 128 512 2048 4096 --seed 2123 2124
```

核对 `summary.json` 中 `status=PASS`、`cases=8`、`steps=24`、`errors=0`，同时检查八组 CASE_DONE。若只委托部署或冒烟，到此汇报。若委托持续压测，冒烟通过后执行下一步。默认有效时长 3600 秒，每组 60 秒，按用户指示调整。

```bash
"${probe[@]}" --duration "${SECONDS_TOTAL:-3600}" --case-duration "${CASE_SECONDS:-60}"
```

持续监控至结束。压测计时不含初始化和异常复算，日志时间为 UTC。正式压测默认遇到瞬时异常会记录首个差异、复算三次并继续。若三次复算均出现异常则提前结束。用户要求首错即停时加 `--stop-on-error`。若超时、被中断或进程退出但报告仍为 RUNNING，按未完成处理。

## 异常处理

- `MISMATCH` 表示观察到计算不一致。保留首次 MISMATCH、DETAIL、RECHECK 及原始日志。若冒烟出现异常，不自动升级到长测。即使复算恢复，也要报告这次不一致。
- `UNSTABLE_REFERENCE` 表示参考值非有限或 5 次基线检查中出现差异。即使 errors 为 0 也不能判为通过。保留 REFERENCE_MISMATCH 或 NONFINITE_REFERENCE 证据，不反复重建参考直至通过。
- `RUNTIME_ERROR` 或无报告时检查 stderr、error.log、CANN 加载情况、设备可见性和实际报错的算子。若仅为 shell 未加载原环境，修正后重试并保留两次记录。不要静默跳过算子、降低精度或修改模型来获得 PASS。
- 单次差异不能直接证明某个硬件单元故障。PASS 只表示测试窗口内未观察到不一致。同卡自比较可能漏掉稳定重复的错误。

## 交付

成功或异常都要取回结果。若使用容器临时目录且按默认路径输出，回到宿主机执行 `docker cp "$C:$WORK/results/." "$OUT/"`。核对宿主机可读的 summary.json、events.jsonl 和可能存在的 error.log。保留原始证据，不向公共仓库上传日志。

向用户汇报以下内容，未执行的阶段明确标记。

- 代码提交、模型名、目标卡及物理到逻辑映射、容器、运行环境、阶段状态。
- 实际有效时长、完成组数、迭代总数、异常迭代数，区分冒烟与正式压测。
- 若有异常，给出首次异常时间、Shape、Seed、Step、检查点、BF16 原值与实际值、异或值、三次复算结果。缺失项写明未采集。
- DS3 重点分开统计 `d_swiglu`、`d_gmm1`、`dW1` 的共现及各自独立出现次数，另列共享专家和 MLA 路径。按每个 Case 的异常迭代数和实际步数计算异常比例。相同种子在两个模型上不代表同一组权重和输入。
- 结果在宿主机的绝对路径。如受阻，附关键报错与仍缺的信息。

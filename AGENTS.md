# MindCluster-AscendNPUBurn-ModelStress 代跑任务单

[GitHub](https://github.com/Destiny-LB/MindCluster-AscendNPUBurn-ModelStress) 是主仓库，[GitCode](https://gitcode.com/qq_18720559/MindCluster-AscendNPUBurn-ModelStress) 是镜像。可从任一仓库获取代码。复现实验时核对提交哈希，仅把需要故障卡验证的实验及其配套对照、分析工具提交到 GitHub 的 `fault-lab` 分支。仅在 CPU 或正常卡上开展的独立实验保留在本地。独立压测入口为 `main.py`。实验四单独调用上游 MatMul 子用例。保留目标机已有的项目和运行环境。

你是目标机上的执行 Agent。在已有的昇腾 PyTorch 容器内，使用用户指定的故障卡及配套对照卡（如有），按对应实验章节执行。请直接执行用户委托的阶段，保留原始证据，并给出便于截图的中文结果摘要，注明实验编号、提交、卡号、关键参数、测量步数、异常步数和结论。不要只复述本文。用户指定的卡、容器、时长和停止条件优先。

## 先定位代码

常规模型为 `simplified_dense`（全连接 Transformer）、`simplified_ds3`（DeepSeek-V3）和 `simplified_qwen3`。若用户只要求开发或审查，不启动压测。执行实验时在宿主机仓库根目录用 `git rev-parse HEAD` 记录提交，用 `git status --short` 确认是否有本地更改。不要覆盖未提交内容。若拿到的是源码包，则记录来源。私有仓库使用目标机获授权的 Git 身份，不在日志或命令中嵌入令牌。

## 先确定容器和卡

1. 复用已有的 NPU 容器、CANN 初始化方式和支持 torch_npu 的 Python 解释器。查本机已有运行记录、`docker ps`、设备映射和 `npu-smi info`。只读核对容器的设备和挂载信息，避免导出含密钥的完整环境。
2. 确认宿主机物理卡号、容器可见设备、`ASCEND_VISIBLE_DEVICES`、`ASCEND_RT_VISIBLE_DEVICES` 与 torch_npu 逻辑编号的对应关系。`--device` 只接受容器内逻辑编号。`--label` 仅用于记录物理卡。不得猜测目标为 0 号卡。若目标不唯一或正在跑其他任务，先报告缺失信息或占用情况，不替换目标卡、不终止其他任务。
3. 部署时复制 `main.py`、`analyze.py` 以及 `sdc_lab/` 和 `cases/` 两个完整目录。优先用已有宿主机挂载目录。否则在宿主机进入仓库根目录，设 `C` 为确认的容器名，执行下列命令并记住 `WORK` 和 `OUT` 的值。

```bash
WORK=$(docker exec "${C:?}" mktemp -d /tmp/modelstress.XXXXXXXX)
OUT=$(mktemp -d "$PWD/npu-sdc-results.XXXXXXXX")
printf 'container_work=%s host_output=%s\n' "$WORK" "$OUT"
docker cp main.py "$C:$WORK/main.py"
docker cp analyze.py "$C:$WORK/analyze.py"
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
- 仅使用已自比较 PASS 且完整的报告。环境、模型源码、套件、轮次、各模型完整参数与重复次数必须匹配，执行顺序和步数可以不同。缺少摘要或版本信息时报告具体缺项，禁止改写元数据来通过比较。
- 读取独立的 compare_*/summary.json，逐目标列出标签、目录、状态和 compared_cases。MISMATCH 或 INPUT_MISMATCH（2）应逐组列出参数、双方用例编号和 keys。INCOMPATIBLE 或 INCONCLUSIVE（3）附缺失、多出项或错误原因。仅全部匹配时返回 PASS（0）。检查原始报告的自比较结论，不能把横向不一致直接认定为硬件故障。

## fault-lab 当前任务 · 实验十二 跨模型计算规模与连续执行时间

使用 `fault-lab` 分支，核实用户指定的卡、物理到逻辑编号映射及当前可用显存。复用容器和 CANN 环境，在项目根目录运行。NPU 只做真实计算和逐步自比较。不同卡、预跑和正式测试分别设置全新的 OUT 目录。原故障机如已获指定，按物理卡 15（ref）、6（target）分别跑。

用 Bash 设置 ROLE（ref 或 target）、OUT、物理号 P 和逻辑号 D。PY 默认 python3。STEPS 必须是 64 的正整数倍。默认 512，故障复测可设 2112 对齐实验十一的固定窗口曝光。若需短预跑，在独立目录单次执行 `python3 -B -u -m sdc_lab.scale --device "$D" --label "physical-$P" --steps 64 --output "$OUT/smoke"`。

```bash
#!/usr/bin/env bash
set -eu
mkdir -p "${OUT:?}"
opts=()
case "${ROLE:?}" in
  ref|target)
    opts+=(--device "${D:?}" --label "physical-${P:?}")
    steps=${STEPS:-512}
    if [ "$ROLE" = target ]; then opts+=(--continue-on-mismatch); fi ;;
  *) exit 1 ;;
esac
for tag in f1 r2 r1 f2; do
  if [ -e "$OUT/$tag" ] || [ -e "$OUT/$tag.log" ]; then echo "Use a fresh OUT" >&2; exit 1; fi
done
for tag in f1 r2 r1 f2; do
  args=()
  case "$tag" in r*) args+=(--reverse);; esac
  case "$tag" in *1) seed=2123;; *2) seed=2136;; esac
  rc=0
  "${PY:-python3}" -B -u -m sdc_lab.scale --steps "$steps" --output "$OUT/$tag" \
    --seed "$seed" "${args[@]}" "${opts[@]}" > "$OUT/$tag.log" 2>&1 || rc=$?
  echo "$rc" > "$OUT/$tag.exit"
  tail -n 5 "$OUT/$tag.log"
  if [ "$rc" != 0 ] && ! { [ "$ROLE" = target ] && [ "$rc" = 2 ]; }; then exit "$rc"; fi
done
"${PY:-python3}" -B -m sdc_lab.scale_analysis "$OUT"
```

- 每轮 20 种形状的 stress 和每类首个形状的 model，共 25 组输入。FP16，MLA 复用实验十一的 8192×12288 锚点。主乘法分别为 KV、QKV、gate_up、QK、专家分组 gate_up。四个等量锚点是 MLA 8192×12288、Dense 1152×4096、FFN 1536×3072、MoE 3456×2048，每步主乘法均为 115,964,116,992 FLOP。Attention 单列。模型其余部分工作量不同。
- Dense stress 的 Q、K 在算分前各缩小一半，FFN 和 MoE stress 在 SwiGLU 前将 gate_up 缩小一半以防 FP16 溢出，均保留原始投影检查点。Attention stress 放大 V，QK 输入保持不变。MoE 先路由、排列，再连续执行分组乘法。所有参考独立复算且检查有限值。
- A 每步读回，B 连续完整前向并逐步提交校验、整窗读回，C 先连续做主乘法，再逐步完成下游和校验、整窗读回。与实验十一相比，这里只集中主乘法，以便及时释放大型注意力中间量。sync16、gap16 在 64 步内每 16 步同步，后者同步后再等待 1 ms。校验与前向共用计时，首报为主机拿到整窗标记的时间。
- work、time 分别以本轮 MLA stress 连续 64 次主乘法的理论运算量、独立预热后 3 次同步墙钟耗时的中位数为目标。用 16 次短测预测宽度（小窗口按容量），取最接近的 4 的倍数，最多 128 步，另受可用显存减去实测工作集的约束。总步数取最近整窗，分母看实际 steps。校准阶段不计入检出。按实际宽度另测乘法段，在 pairs.csv 中与同轮 MLA C64 的实测比值配对，保留偏差，±10% 外单列。不得把等乘法量当作等整图开销，也不得将短测计时当作设备核执行时间。
- 仅 target 对完整的 MISMATCH（2）继续；参考不稳定、非有限或环境错误即停止。保留日志、退出码、四份 scale.json 和 windows.md、windows.csv、positions.csv、pairs.csv（仅 NPU）。按同卡同种子核对正反序输入及参考摘要。汇报每组实际分母、异常步、命中轮、首报、四分位及各位置曝光、连续段和峰值。运行成功只说明该配置下未观察到不一致。
- 实验十一已有四轮原始结果时，另执行 `python3 -B -m sdc_lab.scale_analysis --e11 "$E11_ROOT"`，读取 f1/r2/r1/f2 下的 transfer.json，输出 e11-windows.md、e11-windows.csv、e11-positions.csv。逐步统计全部 hits，保留原报告。截图仅能复核首错，不足以统计所有位置。

### 实验十二补测 · 二次校准连续时长

主试验四轮完整后，在同一代码、容器和卡上使用相同 OUT 和 ROLE。补测单独写入 OUT/match，保留主试验全部数据。若使用部署包，执行 `bash run-match.sh`，或在仓库根目录执行以下等效命令。

```bash
#!/usr/bin/env bash
set -eu
opts=()
case "${ROLE:?}" in
  ref|target)
    opts+=(--device "${D:?}" --label "physical-${P:?}")
    if [ "$ROLE" = target ]; then opts+=(--continue-on-mismatch); fi ;;
  *) exit 1 ;;
esac
if [ -e "${OUT:?}/match" ]; then echo "match already exists" >&2; exit 1; fi
mkdir "$OUT/match"
for tag in f1 r2 r1 f2; do
  rc=0
  "${PY:-python3}" -B -u -m sdc_lab.scale_match "$OUT" --tag "$tag" "${opts[@]}" > "$OUT/match/$tag.log" 2>&1 || rc=$?
  echo "$rc" > "$OUT/match/$tag.exit"
  tail -n 10 "$OUT/match/$tag.log"
  if [ "$rc" != 0 ] && ! { [ "$ROLE" = target ] && [ "$rc" = 2 ]; }; then exit "$rc"; fi
done
"${PY:-python3}" -B -m sdc_lab.scale_match "$OUT"
```

每类只测首个形状的 stress。以同轮 MLA 连续 16 次和 64 次主乘法为两个目标，Attention 只参加短时对照。非 MLA 路径从 64 次开始（显存不足时从实际容量开始），至多三次测量不同宽度，按最近的时长选窗，再用独立的 3 次测量中位数给出偏差。选择过程不使用异常数。核对 match/summary.csv 中的实际宽度、时长比、是否落在 ±10% 内、异常步与窗口分布。若需移机汇总，在主试验和 match 的四轮原始文件齐备后运行 `python3 -B -m sdc_lab.scale_match "$OUT"`。

## 实验十一 跨模型前向调度迁移

用 `fault-lab` 分支。NPU 仅跑真实计算和一致性校验，按上文核实容器、逻辑卡、物理卡和空闲状态。原故障机仅在用户指定时测物理卡 15（ref）和 6（target）。每卡单独保存。不得在 NPU 上执行软件扰动。

在项目根目录设置 PY、OUT 和 ROLE（ref 或 target），另设置 P 为物理卡号、D 为容器逻辑号。用 Bash 执行，默认 NPU 每组 2112 步，确保各调度整窗。首次可在单独目录先测 64 步。不启动 profiler 或 NPU-Burn。

```bash
set -eu
mkdir -p "${OUT:?}"
opts=()
case "${ROLE:?}" in
  ref|target)
    opts+=(--device "${D:?}" --label "physical-${P:?}"); steps=${STEPS:-2112}
    if [ "$ROLE" = target ]; then opts+=(--continue-on-mismatch); fi ;;
  *) exit 1 ;;
esac
for tag in f1 r2 r1 f2; do
  args=()
  case "$tag" in r*) args+=(--reverse);; esac
  case "$tag" in *1) seed=2123;; *2) seed=2136;; esac
  rc=0
  "${PY:-python3}" -B -u -m sdc_lab.transfer --steps "$steps" --output "$OUT/$tag" \
    --seed "$seed" "${args[@]}" "${opts[@]}" > "$OUT/$tag.log" 2>&1 || rc=$?
  echo "$rc" > "$OUT/$tag.exit"
  tail -n 5 "$OUT/$tag.log"
  if [ "$rc" != 0 ] && ! { [ "$ROLE" = target ] && [ "$rc" = 2 ]; }; then exit "$rc"; fi
done
"${PY:-python3}" -B -m sdc_lab.transfer_analysis "$OUT"
```

每轮 5 类路径 × 2 套输入 × 13 组。A 逐步同步、B 连续完整前向、C 按算子分阶段，三者等工作量、同检查点。D 为共享权重的逐层依赖窗口，MLA 多一次转置回投，独立建立参考，单列成本。保留四份 transfer.json、日志、退出码、report.md 和 summary.csv。正常卡出现异常或任何参考失败即停止，目标卡只允许完整测量的 MISMATCH 继续。分析脚本检查同卡同种子正反序，未做跨卡判定。优先看实际首报时间、固定时间内命中轮数、异常步数及峰值内存。

## 实验九 MLA 连续投影与校验

用户委托实验九时，在 `fault-lab` 分支执行。先按上文核对设备和环境。正常机可独立运行、分析，无需另一张卡。仅在用户指定原故障机双卡复测时使用物理卡 15 为基准、6 为目标，两卡同一提交、同一环境。不要替换设备或停止其他任务。实验无需 NPU-Burn 和 profiler。不要对故障机执行软件模拟测试。

1. 在已按上文部署的容器项目根目录，设置 P 为实际物理卡号，D 为容器逻辑号，PY 为解释器，ROLE 为 normal、ref 或 target。每卡用独立的输出目录。在 Bash 中执行下列函数。每阶段核实四套输入各 16 组均完整，参考失败组保留跳过记录。正常卡或基准卡异常时停止。目标卡完整自检异常可继续其余受托阶段。函数返回非零时保留日志并停止。

```bash
mkdir -p "${RESULTS:=./results}"
OUT=$(mktemp -d "$RESULTS/burst-${P:?}.XXXXXXXX")
burst() {
    local tag=$1 rc=0
    shift
    "${PY:-python3}" -B -u -m sdc_lab.mla_schedule --case burst --device "${D:?}" \
        --label "physical-$P" --output "${OUT:?}/$tag" "$@" > "$OUT/$tag.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$tag.exit"
    tail -n 5 "$OUT/$tag.log"
    printf 'physical=%s report=%s exit=%s\n' "$P" "$OUT/$tag/schedule.json" "$rc"
    "${PY:-python3}" -B - "$OUT/$tag/schedule.json" "$rc" "${ROLE:?}" <<'PY'
from pathlib import Path
import sys
from sdc_lab.schedule_analysis import read, validate
r = read(Path(sys.argv[1]))
validate(r)
expected = {"0": "PASS"}
if sys.argv[3] == "target":
    expected.update({"2": "MISMATCH", "3": "UNSTABLE_REFERENCE"})
if sys.argv[3] not in ("normal", "ref", "target") or r["case"] != "burst" or expected.get(sys.argv[2]) != r["status"]:
    raise SystemExit(1)
PY
}
burst smoke --steps 97
```

2. 冒烟单列，97 步覆盖 80 个 KV 缓冲区的首次回绕和尾批。只委托冒烟时到此为止。正式测量按顺序逐轮执行，双卡任务每阶段核对两卡后再继续。

```bash
burst f1 --steps 2100 --seed 2123
burst r2 --steps 2100 --seed 2136 --reverse
burst r1 --steps 2100 --seed 2123 --reverse
burst f2 --steps 2100 --seed 2136
```

3. 保留各卡 OUT 的原始日志、退出码、schedule.json。单卡用 `python3 analyze.py --burst --target "$OUT" --output "$RESULTS"`。双卡的 REF、TARGET 分别指向各卡 OUT，执行 `python3 analyze.py --burst --reference "$REF" --target "$TARGET" --output "$RESULTS"`。返回 report.md、analysis.json 及提交、环境和卡号映射。自检异常时横向 INCONCLUSIVE，输入差异、参考分歧、仲裁、跳过和测量异常分别列出。

4. 每套输入 control、model_unit_w、inv3、model 都运行完整 MLA 前向子图。固定 q2 看批长 1/4/8/16/32/64，固定批长 16 与 64 比较同步 q0 和异步队列 q1/q2/q4。b16q2 对应实验八 F。r16q1/q2/q4 通过 mm 的 out 参数固定轮换 80 份 KV，在 r 组内比较队列深度。动态 b 与固定 r 之间还改变了输出分配方式。地址数只描述 KV 虚拟地址复用，显存为框架分配峰值。报告步数预算内命中轮、实际吞吐和显存，首错步表示逻辑步号。不要用正常卡吞吐推断故障检出率。

## fault-lab 实验八 · MLA 数值覆盖

用户委托实验八时执行本节。使用 `fault-lab` 分支，两卡同一提交。按上文核实设备空闲状态、实际机型、容器和物理到逻辑映射，保留已有工作区。仅在用户指定的原故障机使用物理卡 15 为基准、6 为目标。在其他机器上遵循用户指定的卡号和角色。无需 NPU-Burn 和 profiler，不做故障注入。

1. 按上文部署。在各卡对应的容器项目根目录设置 P 为物理号，D 为确认后的逻辑号，ROLE 为 ref 或 target，PY 为支持 torch_npu 的解释器，RESULTS 为可保留报告的目录。每张卡单独执行下列 Bash 函数。先冒烟，两卡均核对成功再开始正式测量。

```bash
mkdir -p "${RESULTS:=./results}"
OUT=$(mktemp -d "$RESULTS/numeric-${P:?}.XXXXXXXX")
numeric() {
    local tag=$1 rc=0
    shift
    "${PY:-python3}" -B -u -m sdc_lab.mla_schedule --case numeric --device "${D:?}" \
        --label "physical-$P" --output "${OUT:?}/$tag" "$@" > "$OUT/$tag.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$tag.exit"
    tail -n 5 "$OUT/$tag.log"
    printf 'physical=%s report=%s exit=%s\n' "$P" "$OUT/$tag/schedule.json" "$rc"
    "${PY:-python3}" -B - "$OUT/$tag/schedule.json" "$rc" "${ROLE:?}" <<'PY'
from pathlib import Path
import sys
from sdc_lab.schedule_analysis import read, validate
r = read(Path(sys.argv[1]))
validate(r)
expected = {"0": "PASS"}
if sys.argv[3] == "target":
    expected.update({"2": "MISMATCH", "3": "UNSTABLE_REFERENCE"})
if sys.argv[3] not in ("ref", "target") or r["case"] != "numeric" or expected.get(sys.argv[2]) != r["status"]:
    raise SystemExit(1)
PY
}
numeric smoke --steps 36
```

2. 每卡每阶段必须有 24 套输入 × A/F 两组共 48 条记录。若基准异常、程序错误、报告不完整或上述函数返回非零，保留证据并停止。目标卡完整自检异常（程序退出 2 或 3，函数核对后退出 0）继续其余受托阶段。用户指定的停止条件优先。只委托冒烟时到此为止。正式四轮按以下顺序逐轮执行，每轮先核对双卡。

```bash
numeric f1 --steps 2100 --seed 2123
numeric r2 --steps 2100 --seed 2136 --reverse
numeric r1 --steps 2100 --seed 2123 --reverse
numeric f2 --steps 2100 --seed 2136
```

3. 保留两个 OUT 的原始日志、退出码和 schedule.json。REF、TARGET 指向对应的 OUT。在同一提交下执行下列离线分析。冒烟单列。不要将实验七的报告混入。

```bash
python3 analyze.py --schedule --reference "$REF/smoke" --target "$TARGET/smoke" --output "$RESULTS"
python3 analyze.py --schedule-matrix --reference "$REF" --target "$TARGET" --output "$RESULTS"
```

4. 返回 report.md 和 analysis.json，附提交、设备、环境、跨卡输入核对、参考分歧与仲裁、跳过和自检状态。目标自检异常时横向为 INCONCLUSIVE。先列 **F 模型前向** 的命中轮、首错步、异常键、异常步/实测步、批内位置和相对 control/F 的新增与漏掉轮次。再单列 **A 独立投影**。同一步多个键只算一步，跳过不算零命中。逐组核对每步耗时，等步数不代表等时间。

5. 重点分开看以下对照。保留全部零命中记录，单卡多轮无法估计跨卡检出率。

- control、norm、small_w、norm_small_w 使用同一 FP16 样本，分别考察输入 RMSNorm 与 W 乘 1/√12288 的作用。model 和 model_bf16 沿用实验七独立生成的模型样本。model_unit_w 放大模型已量化的权重。
- x_low、x4、x16 和 w_low、w4 单边缩放。inv±3、inv±6 使用 2 的幂做互逆缩放。以实测 KV 摘要判断能否视作相同输出。跨配置差异不算自检异常。
- uniform 由高斯样本经分布函数变换得到，sparse 随机置零约一半，tail 对约千分之一的元素放大 16 倍，均按理论二阶矩校正。tail_small_w 再缩放 W。positive 与 alternate 比较绝对值和归约维两侧同步交替符号。cast_bf16、cast_fp32 由同一 FP16 样本转换。

## fault-lab 实验七 · MLA 前向调度

用户委托实验七时，使用 `fault-lab` 分支，两卡同一提交。若已有工作区有改动，用独立 worktree 保留原现场。沿用上文设备和容器检查，仅在用户指定的故障机上使用物理卡 15 为基准、6 为目标。以实际型号为准。不得更换卡、停止其他服务或注入故障。无需加载 NPU-Burn。

1. 按上文部署 main.py、analyze.py、sdc_lab/ 和 cases/。每卡分别在项目根目录启动独立进程。先设置物理号 P、确认后的容器逻辑号 D、解释器 PY。RESULTS 为可保留报告的父目录。默认跑全套，不能只统计已知敏感配置。

```bash
mkdir -p "${RESULTS:=./results}"
OUT=$(mktemp -d "$RESULTS/schedule-${P:?}.XXXXXXXX")
schedule() {
    local tag=$1 rc=0
    shift
    "${PY:-python3}" -B -u -m sdc_lab.mla_schedule --device "${D:?}" --label "physical-$P" \
        --output "$OUT/$tag" "$@" > "$OUT/$tag.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$tag.exit"
    tail -n 5 "$OUT/$tag.log"
    printf 'physical=%s report=%s exit=%s\n' "$P" "$OUT/$tag/schedule.json" "$rc"
    if [[ $P == 6 && ( $rc == 2 || $rc == 3 ) ]]; then
        "${PY:-python3}" -B -c 'import sys; from pathlib import Path; from sdc_lab.schedule_analysis import read, validate; r=read(Path(sys.argv[1])); validate(r); sys.exit(0 if r["case"]=="all" and r["status"]=={"2":"MISMATCH","3":"UNSTABLE_REFERENCE"}[sys.argv[2]] else 1)' "$OUT/$tag/schedule.json" "$rc"
    else
        return "$rc"
    fi
}
schedule smoke --steps 36
```

2. 每阶段确认两卡均写完 24 组记录。若基准自检异常、环境错误、程序中断或报告不完整，保留原始输出并停止。目标卡自检异常（退出 2 或 3 且完整写出报告）保留证据，继续其余受托阶段。用户指定的停止条件优先。只委托冒烟时到此为止。完整任务依次执行下列命令，每轮核对双卡后再开始下一轮。

```bash
schedule f1 --steps 2100 --seed 2123
schedule r2 --steps 2100 --seed 2136 --reverse
schedule r1 --steps 2100 --seed 2123 --reverse
schedule f2 --steps 2100 --seed 2136
schedule timing --steps 96 --profile
```

3. 取回两个 OUT 完整目录，保留原始日志、退出码、schedule.json 和采集结果。REF、TARGET 分别指向两卡的 OUT 目录，使用同一提交分析。每轮用 `python3 analyze.py --schedule --reference "$REF/$tag" --target "$TARGET/$tag" --output "$RESULTS"`。四轮正式测量齐全后运行 `python3 analyze.py --schedule-matrix --reference "$REF" --target "$TARGET" --output "$RESULTS"`。

4. 返回四轮汇总 report.md 和独立采集表格。保留 analysis.json。明确报告跨卡输入差异、组间参考差异、仲裁与跳过，以及目标卡自检异常时横向 INCONCLUSIVE。分开列出 control、model、bf16、edge 四套配置的异常步数与分母、命中轮、首错步和异常键。不要把参考失败当成测量命中。A 仅作独立投影对照。B–F 同样校验四个前向检查点。重点对比 B/C、D/E、E/F，以及相对 B 新增和漏掉的命中轮。附原始设备型号、逻辑映射、地址数、投影间隙和批末间隙，时间线不可用时注明原因。冒烟、采集与正式测量分开统计。不凭单卡推断普遍检出率。

## fault-lab 实验六 · MLA 连续投影与校验

用户委托实验六时执行本节。使用 `fault-lab` 分支同一提交，仅在用户指定的故障机上以物理卡 15 为基准、6 为目标，记录真实机型。若旧工作区有改动，用新的独立 worktree 保留原现场。按上文核实两张卡的空闲状态、物理到逻辑映射、驱动、CANN 和容器。复用实验四可运行 NPU-Burn 26.2.0 的 Python 解释器。A 必须直接调用原生 MatmulOp，不修改比较规则。不要在故障机进行故障注入。

1. 在容器内项目根目录，为每卡分别设置 P 为物理卡号、D 为逻辑卡号、PY 为解释器。两卡分别用同一阶段参数启动独立进程。RESULTS 指向可保留报告的路径。若包不能自动定位，BURN_ROOT 指向已有的 ascend_npu_burn 包目录。

```bash
mkdir -p "${RESULTS:=./results}"
OUT=$(mktemp -d "$RESULTS/continuity-${P:?}.XXXXXXXX")
probe=("${PY:-python3}" -B -u -m sdc_lab.mla_continuity --device "${D:?}" --label "physical-$P")
if [[ -n "${BURN_ROOT:-}" ]]; then probe+=(--burn-root "$BURN_ROOT"); fi
continuity() {
    local tag=$1 rc=0
    shift
    "${probe[@]}" --output "$OUT/$tag" "$@" > "$OUT/$tag.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$tag.exit"
    tail -n 5 "$OUT/$tag.log"
    printf 'physical=%s report=%s exit=%s\n' "$P" "$OUT/$tag/continuity.json" "$rc"
    if [[ $P == 6 && ( $rc == 2 || $rc == 3 ) ]]; then
        "${PY:-python3}" -B -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if len(r["rows"])==9 and r["status"]=={"2":"MISMATCH","3":"UNSTABLE_REFERENCE"}[sys.argv[2]] else 1)' "$OUT/$tag/continuity.json" "$rc"
    else
        return "$rc"
    fi
}
continuity smoke --steps 36 --seed 2123
```

2. 每阶段核对两卡报告和退出码。基准卡自检异常、进程中断、报告不完整或环境错误时停止并保留现场。目标卡自检 2 或 3 且已写完九组记录时，保留异常并继续用户委托的后续阶段。用户指定的停止条件优先。只要求冒烟时不跑正式测量。完整任务依次执行下列三行，每行完成后先核对该轮双卡结果。

```bash
continuity formal --steps 2100 --seed 2123
continuity reverse --steps 2100 --seed 2136 --reverse
continuity timing --steps 96 --seed 2123 --profile
```

3. 同阶段配对。REF、TARGET 分别是本轮两卡直接含 continuity.json 的目录。执行 `python3 analyze.py --continuity --reference "$REF" --target "$TARGET" --output "$RESULTS"`，展示 report.md 表格，保留 analysis.json、各卡 continuity.json、日志、退出码和独立采集记录。分析退出 0 只代表生成成功。目标自检异常时横向为 INCONCLUSIVE，仍须汇报组内异常。若 timing_error 非空，注明间隙不可用，不用主机平均周期替代。

4. 每轮报告 A–I 参考仲裁和跳过、测量异常步数及分母、首错步、异常键、地址数、平均周期。H 校准单列。先查 A/B 能否复现，再查 B/I 输出轮换、I/C 调度、D/H 周期、D/E 检查点和 F/G 批末间隙。若实际地址数或周期不匹配，标注限制。A 恒在首位，反序轮也更换了种子。性能采集独立汇报，不并入正式异常率。实验六 E 对应实验四 C。单独 A 命中不能算模型检出。

## fault-lab 实验四 MatMul 到 MLA 六组对照

用户委托实验四时执行本节。使用 `fault-lab` 分支的同一提交，仅在用户指定的故障机上以物理 15 为基准、6 为目标。核对实际型号，保留原始 device_name。按前文确认卡空闲、逻辑映射、驱动版本和容器。两个进程应使用同一环境。不要在两张卡之间传输张量。

1. 使用已有可运行 NPU-Burn 26.2.0 MatMul 的容器。确保 PY 指向对应 Python，能读取驱动版本。优先自动定位已安装的 `ascend_npu_burn`，也可给命令追加 `--burn-root` 指向含 benchmarks、common 的可信安装目录。若导入失败，检查 CANN 环境和安装位置。禁止用手写 MatMul 代替 A 组。
2. 每张卡在项目根目录执行下列 Bash。D 为核实后的逻辑号，P 为对应物理号。每次使用新的 OUT，保留退出码及每个目录的 bridge.json。

```bash
OUT=$(mktemp -d "${RESULTS:-.}/bridge-${P:?}.XXXXXXXX")
bridge() {
    local tag=$1 rc=0
    shift
    "${PY:-python3}" -B -m sdc_lab.mla_bridge --device "${D:?}" --label "physical-$P" --output "$OUT/$tag" "$@" || rc=$?
    printf 'physical=%s output=%s exit=%s\n' "$P" "$OUT/$tag" "$rc"
    return "$rc"
}
bridge smoke --steps 3 --seed 2123
```

3. 冒烟通过且委托包含正式测量时，先运行 `bridge formal --steps 2100 --seed 2123`。第二轮为 `bridge reverse --steps 2100 --seed 2136 --reverse`，保持 A 在首位。用户只要求一轮时仅做第一轮。若目标自检异常（2、3），保存报告，按用户指定的停止条件处理。若用户明确要求异常后继续，使用 if 捕获退出码。环境错误、中断、基准自检异常时停止分析并报告原因。
4. 同阶段按卡配对，用 `python3 analyze.py --bridge --reference "$REF" --target "$TARGET" --output "$OUT"` 汇总。REF 和 TARGET 是直接包含 bridge.json 的目录。各轮分别展示 report.md，保留 analysis.json。分析进程退出 0 只表示汇总成功。A 使用原生单份参考和异步校验。B–F 分开报告参考分歧、测量异常和首个异常步，区分 kv 与梯度。目标卡自检异常时横向结果为 INCONCLUSIVE。输入摘要存在差异时标清对应组和字段。
5. 先看 A 是否命中。A 没命中时不能据此判定故障消失或 RMSNorm 掩盖故障。A–D 同操作数，E 改变归一化与反向链，F 更换数据来源。两轮同时改变 seed 和顺序，不单独归因。记录完整状态，勿将单独 A/B 命中计入模型检出。

## fault-lab 实验三 · MLA 十二组

用户委托 MLA 实验三时，仅跑 `mla_coverage`。仅当用户明确点名 FFN 五组时改用 `ffn_scaling`。两项共用下面的流程，分别生成报告。三个主要分支为 `main`（端到端训练）、`block-stress`（Block 压测与回归）和 `fault-lab`（真实故障卡实验交付）。更新旧克隆时先核实 origin 指向主仓，执行 `git fetch --prune origin`。本地有改动或分支冲突时保留原工作目录，用 `git worktree add --detach <新的空闲路径> <已核实的提交哈希>`。记录两卡使用的同一提交。

1. 按用户指定的基准卡、目标卡分别核实设备映射。此次约定物理卡 15 为基准、6 为目标，仅适用于用户指定的故障卡机器。没有这对卡时不要自行替换。核对两卡的驱动、CANN、torch、torch_npu 和芯片型号。仅在用户指定卡空闲时运行。
2. 在容器的项目目录内为每张卡分别设好 D 和 P。先核对计划与环境，再执行同一阶段。保留每次的 Report 目录和退出码。下面 Bash 函数会原样返回异常退出码，在启用 set -e 时用 if 接收。

```bash
suite=mla_coverage
probe=("${PY:-python3}" -u main.py --suite "$suite" --device "${D:?}" --label "physical-${P:?}" --output "${RESULTS:-./results}/$suite/card-$P")
"${probe[@]}" --list-cases
"${probe[@]}" --check-env
run_phase() {
    local rc=0
    "${probe[@]}" "$@" || rc=$?
    printf 'physical=%s exit=%s\n' "$P" "$rc"
    return "$rc"
}
if run_phase --smoke; then echo "检查冒烟报告"; else echo "保留异常报告并核对退出码"; fi
```

3. MLA 计划 M01–M12，8192 tokens，输出宽度 576，具体顺序见 README。冒烟每个可测组 3 步，全通过共 36 步。若两卡冒烟均通过且委托包含正式测量，在各自的 shell 中用 `run_phase --case-duration 30` 运行单遍，每卡最多 360 秒有效测量。不要加 --duration、--no-digest 或 --stop-on-error。若目标卡冒烟退出 2 或 3，保留同阶段双卡报告，先做下面的分析。仅在用户明确要求异常后仍做正式测量时继续。环境错误、进程中断或基准卡异常时先报告阻塞原因。
4. 将同一阶段两个完整 Report 目录放在同一文件系统，设 REF 和 TARGET 为实际路径，指向含 summary.json 的目录。不能使用 ENV_OK 或其他轮次的目录。在本次提交的项目根目录运行，分析只需要 Python 标准库。

```bash
python3 analyze.py --reference "${REF:?}" --target "${TARGET:?}" --output "${RESULTS:-./results}"
```

5. 展示 `report.md` 的完整表格和判读，保留 `analysis.json` 及两卡原始报告。分析脚本退出 0 只表示汇总成功。列出参考异常及仲裁对、跳过组、每组测量异常步率、首次异常步、异常检查点、DETAIL 元素数。目标卡自检未通过时横向结论为 INCONCLUSIVE，仍须汇报组内证据。基准卡组间核对不满足时不要推断敏感因素。

- MLA 重点区分前五组与后七组的命中情况。分别列出 kv、d_kv、dWkva 及其他异常检查点。核对 M01/M02 和 M04/M05 的置零对照、M04/M06 和 M07/M08 的宽度对照、M11/M12 的互逆缩放。最后一对的基准输出应仅 dWkva 不同。不要把跨组的正常数值差异计成异常。
- 复测 FFN 五组时将上方 `suite=mla_coverage` 替换成 `suite=ffn_scaling`。A、D、G、O、P 均为 FP32，固定 4096 / 4096 / 11056、seed 2123。冒烟 15 步，正式最多 150 秒。核对 A/O、G/P 各自的前向摘要和 A/P、G/O 各自的 d_gate_up、d_norm、dWgate_up。

## 投影层实验任务

若用户要求验证投影层实验，按下方通用流程构造 probe，设置 `models=(all)`，先用 `selection=(--suite projection)`，再独立用 `selection=(--suite transfer)`。分别运行并保留两套报告。仅要求其中一套时只跑该套。每套在各张指定卡上采用相同计划，避免用 `--duration` 截断。两套独立判读，一套发现异常仍保留另一套的验证机会。仅在用户指定基准且同套双方完整 PASS 时进行横向比较。

- projection 共 16 组，冒烟 48 步，默认计时 8 分钟。按子图、tokens、hidden、width、precision、profile、seed 汇报首错与检查点。区分 FFN 的 gate_up、swiglu、down、out 以及 MLA 拆分前的 kv。
- transfer 共 11 组，冒烟 33 步，默认计时 5 分 30 秒。分开汇报 linear_probe 4 组和 swiglu_block、ffn_block 共 7 组。只有前者出错时，结论为独立 MatMul 对照命中，模型子图未复现。核对 sigma3、sigma8 两对子图的 Down 权重摘要。HF32 用 float32 存储，不与 FP32 跨组判错。
- 上游算子级对照只在用户委托时另跑。根据实际加载的配置核实 M/K/N、dtype、pattern，不能只按用例编号反推。对照已知好卡和故障卡时，记录每套首个异常的耗时、异常组数、参考失败组数、异常步数及总步数。无需把原始日志发到仓库。

## 运行模型压测

在容器内的 Bash 中设定逻辑编号 D、物理卡标记 P、Python 解释器 PY。记录每次命令、Report 路径、退出码和最终状态。一张卡上顺序执行，使用同一个入口调度多个模型。不得并发占用同一张卡。

- 用户指定覆盖测试时使用 `coverage`，原始矩阵用 `baseline`，分轮巡检用 `rotation`。只要求原有手动压测时沿用下方手动模式。基准数据仅来自 910B4，目标机必须先验证。
- 以下示例展示三个模型的覆盖集。按委托范围设置 models 和 selection 数组。仅测一个模型时，例如 `models=(simplified_ds3)`。全量轮换使用 `selection=(--suite rotation)`。指定轮次用 `selection=(--suite rotation --round 2)`。轮号仅支持 1、2、3。每轮都包含三个模型。跨进程巡检时记录已完成的轮号，按 1、2、3 循环显式指定。省略 `--round` 会执行全部三轮。
- 运行指定套件时不要追加手动参数。如果缺少 cases 文件，先检查部署副本。不要通过删除套件参数或跳过不支持的配置获取 PASS。

```bash
export OMP_NUM_THREADS=2
models=(all)
selection=(--suite coverage)
probe=("${PY:-python3}" -u main.py --model "${models[@]}" --device "${D:?}" --label "physical-${P:?}" --output "${RESULTS:-./results}")
"${probe[@]}" "${selection[@]}" --list-cases
"${probe[@]}" "${selection[@]}" --check-env
```

确认计划与委托一致，且环境检查退出码为 0、状态为 ENV_OK。若只要求环境检查，在此结束。检查接口存在不能替代实际前反向验证。需冒烟时运行同一计划。

```bash
"${probe[@]}" "${selection[@]}" --smoke
```

核对 `summary.json`，冒烟通过应满足 PASS、total_errors=0、skipped_cases=0、cases=planned_cases、steps=3×cases，逐模型核对 by_model。全模型 baseline、coverage 和完整 rotation 分别为 24、88、171 组。轮换每轮 57 组（Dense 13、Qwen3 22、DS3 22），单轮冒烟应完成 171 步，完整三轮冒烟应完成 513 步。检查点数 Dense 26、DS3 43、Qwen3 26。三模型的 `d_norm1_input_fp32` 和两个 MoE 模型的 `router_scores` 为 FP32，其余为 BF16。检查 `d_norm1_input_fp32` 和 `d_norm1_input` 时，注意二者分别记录第一处 RMSNorm 反向在精度转换前后的分支梯度。冒烟或环境验证中止时保留证据，未经委托不升级到正式压测。

用户要求按用例库正式压测一遍时，冒烟通过后运行下列命令。`coverage` 默认每组 30 秒，全部 88 组有效测量 44 分钟（Dense 16 组，Qwen3 和 DS3 各 36 组）。`rotation` 默认每组 30 秒，全模型单轮有效测量 28 分 30 秒，完整三轮 85 分 30 秒。`baseline` 默认每组 30 秒，全部 24 组有效测量 12 分钟。只有用户另行指定单组时长时才追加 `--case-duration`。不要自动附加总时长。若明确指定总时长，追加 `--duration`，所有模型共享预算，可能截断最后一组或重复执行计划。核对实际完成的用例，不能将截短的测量描述为完整覆盖。

```bash
"${probe[@]}" "${selection[@]}"
```

手动模式将 selection 换成手动参数。原单模型矩阵例为 `selection=(--seq-length 128 512 2048 4096 --seed 2123 2124)`。按上文检查环境、冒烟。手动正式压测默认总时长 3600 秒，每组 60 秒。Dense 可传 --ffn-width，MoE 可传 --experts、--topk、--expert-width，取值见 README。每次修改 models 后重新构造 probe。

有效测量时间不含初始化、参考建立和首次测量异常的取证时间。日志时间用 UTC。每组只在首次测量异常时详细取证，之后继续逐步全量比较并累计统计，不追加复算。用户要求首错即停时加 `--stop-on-error`。若超时、被中断或仍显示 RUNNING，按未完成处理。

## 异常处理

- 预热后比较 A 和 B 的全部检查点。出现差异或非有限值时只追加一次 C。保留 REFERENCE_MISMATCH、NONFINITE_REFERENCE、DETAIL 和 REFERENCE_ARBITRATION。报告仲裁选择的完整参考对（AC、BC 或无），不能把 A 当成已知正确值。
- 两份有限结果完全一致即可继续测量。仲裁恢复仍计一次参考异常。没有有效参考时程序记录 CASE_SKIPPED 并默认继续下一组，允许同一冒烟计划执行完。不要从外部重试至通过。指定测量时长时若整轮均无法测量，程序记录 NO_MEASURABLE_CASES 并结束。
- `MISMATCH`（2）可能来自参考异常经仲裁恢复，也可能来自测量差异。后者须保留每组首次 MISMATCH、对应 DETAIL 及 CASE_DONE。当前代码不生成 RECHECK。`UNSTABLE_REFERENCE`（3）表示未能建立有效参考。两种退出码都要取回结果，不要因 shell 遇到非零退出码而遗漏报告。冒烟出现异常时不自动升级到长测。
- 单遍计划按 cases + skipped_cases 对照 planned_cases。分别列出已测、参考不稳定跳过和未完成的用例。检查 skipped_cases，即使最终状态是其他提前终止原因也要报告已跳过的用例。
- `RUNTIME_ERROR` 或无报告时检查 stderr、error.log、CANN 加载情况、设备可见性和实际报错的算子。若仅为 shell 未加载原环境，修正后重试并保留两次记录。不要静默跳过算子、降低精度或修改模型来获得 PASS。
- 单次差异不能直接证明某个硬件单元故障。PASS 只表示测试窗口内未观察到不一致。同卡自比较可能漏掉稳定重复的错误。

## 交付

成功或异常都要取回结果。若使用容器临时目录且按默认路径输出，回到宿主机执行 `docker cp "$C:$WORK/results/." "$OUT/"`。核对宿主机可读的 plan.json、summary.json、events.jsonl 和可能存在的 error.log。保留原始证据，不向公共仓库上传日志。

向用户汇报以下内容，未执行的阶段明确标记。

- 代码提交、模型名、目标卡及物理到逻辑映射、容器、运行环境、阶段状态。
- 实际有效时长、完成组数、跳过组数 skipped_cases、参考异常组次 reference_errors、测量步数 steps、测量异常迭代数 errors、异常总数 total_errors（参考异常组次加测量异常迭代数）。区分冒烟与正式压测。
- 若有异常，给出首次异常时间、模型、round、slot、cycle、Tokens、FFN 宽度或专家数、TopK 与路由专家宽度（expert_width）、Seed、Step、检查点、检查点数据类型、原值与实际值、异或值。区分参考阶段的 DETAIL（pair=AB）和测量阶段的 DETAIL（带 case_step）。后续测量异常只统计，不推断其具体坐标、位差或复算结果。
- 逐组读取 CASE_DONE 的 case_errors、case_error_rate、max_error_streak、checkpoint_errors 和 error_signatures。不要按 MISMATCH 日志条数计算异常步数，也不要把各检查点的次数相加作为异常步数。未完成时可用最近的 PROGRESS 报告阶段统计，注明采集时点。
- 根据 error_signatures 中每组 keys 对应的 count 统计共现。DS3 重点分开统计 `d_swiglu`、`d_gmm1`、`dW1` 的共现及各自独立出现次数，另列共享专家和 MLA 路径。按每个 CASE_DONE 的 case_errors 与 case_steps 计算异常比例。只用测量异常计算异常率，未测用例不计算。相同种子在两个模型上不代表同一组权重和输入。
- 结果在宿主机的绝对路径。如受阻，附关键报错与仍缺的信息。

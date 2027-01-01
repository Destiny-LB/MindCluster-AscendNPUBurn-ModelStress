# fault-lab · 目标机 Agent 通用任务单

用户只要求开发或审查时，不启动压测。收到代跑任务后，从 [实验索引](README.md) 定位并阅读对应的 `experiments/<任务>/AGENTS.md`。按用户指定的实验、阶段、卡、容器、时长与停止条件执行。没有默认任务。无法唯一确定实验或设备时，报告缺失信息。只委托冒烟时到此为止，不自动升级为正式或补测。

## 1. 核对现场

- 在宿主机仓库根目录记录 `git rev-parse --short=12 HEAD` 和 `git status --short`。确认是本次交付的 fault-lab 提交，镜像也核对哈希。保留已有工作区与未提交改动。源码包记录来源，无法确认提交填 `unknown`。有本地改动时注明 `-dirty`。
- 复用已有 CANN、torch_npu 解释器和容器。查看 `docker ps`、设备映射、已有挂载和 `npu-smi info`，不导出完整环境。核实芯片型号、可用显存、驱动和软件版本。
- 核实物理号 P、容器可见设备、ASCEND_VISIBLE_DEVICES、ASCEND_RT_VISIBLE_DEVICES 与逻辑号 D 的对应关系。`--device` 用 D，`--label` 用 `physical-$P`。ROLE 来自用户指定的角色，基准为 ref，目标为 target。卡被占用或映射不明先报告，不换卡、不停止其他任务。
- 两卡对照使用同一提交和实验条件。每卡、每阶段用新的结果目录，单卡串行。禁止在故障机注入扰动、更改驱动镜像、替换算子或放宽比较规则。

## 2. 部署与执行

E013 至 E016 使用固定提交的 Block 执行器，按 [E013 任务单](experiments/E013/AGENTS.md)、[E014 任务单](experiments/E014/AGENTS.md)、[E015 任务单](experiments/E015/AGENTS.md) 或 [E016 任务单](experiments/E016/AGENTS.md) 单独导出、复制和生成报告，跳过下方通用复制与报告命令。

### 无金标任务

- 用户指定无金标时，所有卡都用 `--role target`，包括阳性对照。不要从待测卡中选金标。按各任务单执行冒烟和正式阶段，保留每卡自检、卡内参考仲裁和完整摘要。无金标时只省略金标相关条件及横向比较。金标原本应当参与但运行失败时，仍需报告失败，不得静默改为无金标。
- 汇总时省略 `--ref`，至少传一个目标。从总览到明细页均应显示“无金标 · 仅自检 · 横向比较未执行”。`compare.json` 为每个目标记录 `NOT_RUN` 和 `NO_REFERENCE`。报告按卡分列自检结果，不作跨卡判定。自检 PASS 不能排除稳定重复的错误。
- 保存本次导出目录和各卡完整结果（含摘要）。金标恢复并收到补跑委托后，使用同一导出包、相同环境与计划单独跑 `--role ref`。用同一阶段的金标与原目标目录，在新目录重新生成有金标报告。不要改角色、标签或提交记录。仅完整自检 PASS 且条件匹配的结果可横向比较。

### 其他任务

优先使用现有挂载。需复制时，在宿主机仓库根目录设置 C 为已确认的容器名，保留以下两个路径。实验任务单中的 OUT 为容器内实验目录。

```bash
WORK=$(docker exec "${C:?}" mktemp -d /tmp/modelstress.XXXXXXXX)
HOST_OUT=$(mktemp -d "$PWD/npu-sdc-results.XXXXXXXX")
printf 'container_work=%s host_output=%s\n' "$WORK" "$HOST_OUT"
docker cp main.py "$C:$WORK/main.py"
docker cp analyze.py "$C:$WORK/analyze.py"
docker cp sdc_lab "$C:$WORK/sdc_lab"
docker cp cases "$C:$WORK/cases"
```

容器内进入项目根目录，加载已有环境，PY 设为已验证的解释器。若任务单列出额外脚本或配置，按仓库相对路径一并部署。按照对应任务单执行。保留各阶段命令、日志、退出码和原始文件。对 `main.py` 报告还需读 [取证规则](experiments/block/reporting.md)。

基准异常、环境错误、证据缺失或程序中断时保留现场并报告。目标自检异常时，仅按对应任务单与用户停止条件决定是否继续。分析成功仅表示汇总完成。不得重跑至通过或将跳过组计为零命中。对照不成立时不推断跨卡差异或硬件根因。

## 3. 生成可拍照的离线 HTML

在本次代码根目录运行。REPORT_DIR 按下表指定，COMMIT 使用实测代码的记录，PHASE 写明冒烟、正式、采集或补测。分析多张卡时以目标卡为主体，ROLE 用 target。单卡按实际角色填写。

| 任务 | REPORT_DIR |
|---|---|
| E011、E012 | 单卡四轮根目录，直接包含 f1、r2、r1、f2。先完成原任务单分析。E012 补测只追加 `--match`，仍传主试验根目录 |
| E003、FFN、E004、E006、E007、E008、E009 | 本轮 `analyze.py` 输出的目录，直接包含 analysis.json。E009 使用完整四轮分析 |
| 单卡 `main.py` | 实际测量 Report，直接包含 summary.json、plan.json、events.jsonl。不要传 ENV_OK 或 compare 目录 |

```bash
"${PY:-python3}" -B -m sdc_lab.photo_report "${REPORT_DIR:?}" \
  --commit "${COMMIT:?}" --phase "${PHASE:?}" --role "${ROLE:?}"
```

新实验如有专用分析命令，按对应任务单生成同样可离线打开的 HTML。通用命令生成 `report.html`，补测为 `match/report.html`。不覆盖已有文件。缺轮、提前终止、仅有独立预跑等不满足分析条件时，保留原始输出并说明缺项，不补造完整结论。关键参数和双卡判读仍以原任务单的分析为准。

## 4. 交付

若使用容器临时目录，在宿主机用 `docker cp "$C:$CONTAINER_RESULTS/." "$HOST_OUT/"` 复制真实结果目录，CONTAINER_RESULTS 设为本次容器内结果的绝对路径。核对 HTML 可打开、卡号和步数与原始记录一致。原始证据留在目标机，不上传公共仓库。

向用户给出宿主机上 HTML 的绝对路径、建议拍摄的页码、实际设备映射和未完成项。E013 至 E016 默认只需拍总览。有新增命中或需要追查时再展开异常位置。历史报告可从页脚跳转章节。若只有校准或组间参考分歧，另拍独立核对页。无需生成图片或要求用户传回日志。若失败，说明受阻阶段、退出码、关键报错与证据位置。

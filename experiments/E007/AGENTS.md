# E007 · MLA 前向调度

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。 [实验说明](README.md)

双卡使用同一提交，核实设备和容器。无需加载 NPU-Burn。

1. 按根任务单部署 main.py、analyze.py、sdc_lab/ 和 cases/。每卡分别在项目根目录启动独立进程。先设置物理号 P、确认后的容器逻辑号 D、解释器 PY。RESULTS 为可保留报告的父目录。默认跑全套，不能只统计已知敏感配置。 ROLE 设为 ref 或 target。

```bash
case "${ROLE:?}" in ref|target) ;; *) exit 1 ;; esac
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
    if [[ ${ROLE:?} == target && ( $rc == 2 || $rc == 3 ) ]]; then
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

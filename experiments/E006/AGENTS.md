# E006 · MLA 连续投影与校验

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。 [实验说明](README.md)

双卡使用同一提交，记录真实机型。复用实验四可运行 NPU-Burn 26.2.0 的 Python 解释器。A 必须直接调用原生 MatmulOp，不修改比较规则。

1. 在容器内项目根目录，为每卡分别设置 P 为物理卡号、D 为逻辑卡号、PY 为解释器。两卡分别用同一阶段参数启动独立进程。RESULTS 指向可保留报告的路径。若包不能自动定位，BURN_ROOT 指向已有的 ascend_npu_burn 包目录。 ROLE 设为 ref 或 target。

```bash
case "${ROLE:?}" in ref|target) ;; *) exit 1 ;; esac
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
    if [[ ${ROLE:?} == target && ( $rc == 2 || $rc == 3 ) ]]; then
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

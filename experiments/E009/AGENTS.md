# E009 · MLA 连续投影与校验

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。

用户委托实验九时，在 `fault-lab` 分支执行。先按根任务单核对设备和环境。单卡可独立分析。双卡复测使用相同提交与环境。无需 NPU-Burn 和 profiler。

1. 在已按根任务单部署的容器项目根目录，设置 P 为实际物理卡号，D 为容器逻辑号，PY 为解释器，ROLE 为 normal、ref 或 target。每卡用独立的输出目录。在 Bash 中执行下列函数。每阶段核实四套输入各 16 组均完整，参考失败组保留跳过记录。正常卡或基准卡异常时停止。目标卡完整自检异常可继续其余受托阶段。函数返回非零时保留日志并停止。

```bash
case "${ROLE:?}" in ref|target|normal) ;; *) exit 1 ;; esac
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

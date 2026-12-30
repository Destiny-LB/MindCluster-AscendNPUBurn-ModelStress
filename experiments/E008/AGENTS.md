# E008 · MLA 数值覆盖

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。

用户委托实验八时执行本节。使用 `fault-lab` 分支，两卡同一提交。按根任务单核实设备空闲状态、实际机型、容器和物理到逻辑映射，保留已有工作区。无需 NPU-Burn 和 profiler。

1. 按根任务单部署。在各卡对应的容器项目根目录设置 P 为物理号，D 为确认后的逻辑号，ROLE 为 ref 或 target，PY 为支持 torch_npu 的解释器，RESULTS 为可保留报告的目录。每张卡单独执行下列 Bash 函数。先冒烟，两卡均核对成功再开始正式测量。

```bash
case "${ROLE:?}" in ref|target) ;; *) exit 1 ;; esac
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

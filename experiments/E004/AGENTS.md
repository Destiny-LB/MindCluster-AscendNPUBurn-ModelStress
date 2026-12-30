# E004 · 从 MatMul 到 MLA

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。 [实验说明](README.md)

双卡使用同一提交和环境。保留原始 device_name。不要在两张卡之间传输张量。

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

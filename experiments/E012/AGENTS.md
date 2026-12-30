# E012 · 跨模型计算规模与连续执行时间

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。

使用 `fault-lab` 分支，核实用户指定的卡、物理到逻辑编号映射及当前可用显存。复用容器和 CANN 环境，在项目根目录运行。NPU 只做真实计算和逐步自比较。不同卡、预跑和正式测试分别设置全新的 OUT 目录。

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
  if [ -e "$OUT/$tag" ] || [ -e "$OUT/$tag.log" ] || [ -e "$OUT/$tag.exit" ]; then echo "Use a fresh OUT" >&2; exit 1; fi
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
- 实验十一已有四轮原始结果时，另执行 `python3 -B -m sdc_lab.scale_analysis --e11 "$E11_ROOT"`，读取 f1/r2/r1/f2 下的 transfer.json，输出 e11-windows.md、e11-windows.csv、e11-positions.csv。逐步统计全部 hits，保留原报告。仅有首错时不能推算全部位置。

### 实验十二补测 · 二次校准连续时长

主试验四轮完整后，在同一代码、容器和卡上使用相同 OUT 和 ROLE。补测单独写入 OUT/match，保留主试验全部数据。仅在用户明确委托补测时执行下列命令。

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

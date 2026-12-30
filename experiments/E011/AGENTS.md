# E011 · 跨模型前向调度迁移

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。

用 `fault-lab` 分支。NPU 仅跑真实计算和一致性校验，按根任务单核实容器、逻辑卡、物理卡和空闲状态。每卡单独保存。不得在 NPU 上执行软件扰动。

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
  if [ -e "$OUT/$tag" ] || [ -e "$OUT/$tag.log" ] || [ -e "$OUT/$tag.exit" ]; then
    echo "Use a fresh OUT" >&2
    exit 1
  fi
done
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

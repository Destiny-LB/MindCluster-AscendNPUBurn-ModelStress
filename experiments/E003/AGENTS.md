# E003 · MLA 十二组与 FFN 缩放对照

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。 [实验说明](README.md)

用户委托 MLA 实验三时，仅跑 `mla_coverage`。仅当用户明确点名 FFN 五组时改用 `ffn_scaling`。两项共用下面的流程，分别生成报告。

1. 按用户指定的基准卡、目标卡分别核实设备映射。核对两卡的驱动、CANN、torch、torch_npu 和芯片型号。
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

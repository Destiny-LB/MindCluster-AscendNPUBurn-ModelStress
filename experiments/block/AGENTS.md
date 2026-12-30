# block · 历史 Block 配套对照

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。 [实验说明](README.md)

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

手动模式将 selection 换成手动参数。原单模型矩阵例为 `selection=(--seq-length 128 512 2048 4096 --seed 2123 2124)`。按根任务单检查环境、冒烟。手动正式压测默认总时长 3600 秒，每组 60 秒。Dense 可传 --ffn-width，MoE 可传 --experts、--topk、--expert-width，取值见 README。每次修改 models 后重新构造 probe。

有效测量时间不含初始化、参考建立和首次测量异常的取证时间。日志时间用 UTC。每组只在首次测量异常时详细取证，之后继续逐步全量比较并累计统计，不追加复算。用户要求首错即停时加 `--stop-on-error`。若超时、被中断或仍显示 RUNNING，按未完成处理。

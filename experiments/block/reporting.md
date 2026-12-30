# main.py 自比较报告与横向复核

## 横向比较任务

用户要求横向比较时，只使用用户指定的正常卡报告作为基准。不要自动选卡、投票或收集远端报告。设 REF 为基准报告目录，targets 数组存放每个目标的具体报告目录。不要把 --check-env 的输出或包含多个运行的父目录传给比较命令。该操作在 CPU 上即可完成。

```bash
python3 main.py --compare --reference "${REF:?}" --target "${targets[@]}" --output "${RESULTS:-./results}"
```

- 新的自比较默认保存 digests.jsonl，四线程异步采集全量输入和参考输出。取回报告时保持 summary.json、plan.json、digests.jsonl 和 events.jsonl 在原目录。采集前确认容器内能读取宿主机的驱动版本文件（默认 /usr/local/Ascend/driver/version.info，也可通过 ASCEND_DRIVER_HOME 指定目录）。核对 digests.cases、digests.collection_s 和 digests.wait_s。仅当用户明确要求关闭摘要时传 --no-digest。
- 仅使用已自比较 PASS 且完整的报告。环境、模型源码、套件、轮次、各模型完整参数与重复次数必须匹配，执行顺序和步数可以不同。缺少摘要或版本信息时报告具体缺项，禁止改写元数据来通过比较。
- 读取独立的 compare_*/summary.json，逐目标列出标签、目录、状态和 compared_cases。MISMATCH 或 INPUT_MISMATCH（2）应逐组列出参数、双方用例编号和 keys。INCOMPATIBLE 或 INCONCLUSIVE（3）附缺失、多出项或错误原因。仅全部匹配时返回 PASS（0）。检查原始报告的自比较结论，不能把横向不一致直接认定为硬件故障。

## 异常处理

- 预热后比较 A 和 B 的全部检查点。出现差异或非有限值时只追加一次 C。保留 REFERENCE_MISMATCH、NONFINITE_REFERENCE、DETAIL 和 REFERENCE_ARBITRATION。报告仲裁选择的完整参考对（AC、BC 或无），不能把 A 当成已知正确值。
- 两份有限结果完全一致即可继续测量。仲裁恢复仍计一次参考异常。没有有效参考时程序记录 CASE_SKIPPED 并默认继续下一组，允许同一冒烟计划执行完。不要从外部重试至通过。指定测量时长时若整轮均无法测量，程序记录 NO_MEASURABLE_CASES 并结束。
- `MISMATCH`（2）可能来自参考异常经仲裁恢复，也可能来自测量差异。后者须保留每组首次 MISMATCH、对应 DETAIL 及 CASE_DONE。当前代码不生成 RECHECK。`UNSTABLE_REFERENCE`（3）表示未能建立有效参考。两种退出码都要取回结果，不要因 shell 遇到非零退出码而遗漏报告。冒烟出现异常时不自动升级到长测。
- 单遍计划按 cases + skipped_cases 对照 planned_cases。分别列出已测、参考不稳定跳过和未完成的用例。检查 skipped_cases，即使最终状态是其他提前终止原因也要报告已跳过的用例。
- `RUNTIME_ERROR` 或无报告时检查 stderr、error.log、CANN 加载情况、设备可见性和实际报错的算子。若仅为 shell 未加载原环境，修正后重试并保留两次记录。不要静默跳过算子、降低精度或修改模型来获得 PASS。
- 单次差异不能直接证明某个硬件单元故障。PASS 只表示测试窗口内未观察到不一致。同卡自比较可能漏掉稳定重复的错误。

## 取证字段

- 代码提交、模型名、目标卡及物理到逻辑映射、容器、运行环境、阶段状态。
- 实际有效时长、完成组数、跳过组数 skipped_cases、参考异常组次 reference_errors、测量步数 steps、测量异常迭代数 errors、异常总数 total_errors（参考异常组次加测量异常迭代数）。区分冒烟与正式压测。
- 若有异常，给出首次异常时间、模型、round、slot、cycle、Tokens、FFN 宽度或专家数、TopK 与路由专家宽度（expert_width）、Seed、Step、检查点、检查点数据类型、原值与实际值、异或值。区分参考阶段的 DETAIL（pair=AB）和测量阶段的 DETAIL（带 case_step）。后续测量异常只统计，不推断其具体坐标、位差或复算结果。
- 逐组读取 CASE_DONE 的 case_errors、case_error_rate、max_error_streak、checkpoint_errors 和 error_signatures。不要按 MISMATCH 日志条数计算异常步数，也不要把各检查点的次数相加作为异常步数。未完成时可用最近的 PROGRESS 报告阶段统计，注明采集时点。
- 根据 error_signatures 中每组 keys 对应的 count 统计共现。DS3 重点分开统计 `d_swiglu`、`d_gmm1`、`dW1` 的共现及各自独立出现次数，另列共享专家和 MLA 路径。按每个 CASE_DONE 的 case_errors 与 case_steps 计算异常比例。只用测量异常计算异常率，未测用例不计算。相同种子在两个模型上不代表同一组权重和输入。
- 结果在宿主机的绝对路径。如受阻，附关键报错与仍缺的信息。

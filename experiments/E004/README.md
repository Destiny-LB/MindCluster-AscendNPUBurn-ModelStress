# 可选对照实验 · 从 MatMul 到 MLA

实验四和实验六需要已有兼容的 Ascend NPU-Burn 26.2.0 环境。固定 FP16、8192 × 12288 × 576。A 直接调用上游 `MatmulOp.subcase_run`，采用命令行的直接初始化方式和独立校验流。为便于配对，固定随机种子并单独执行这一个子用例。无法还原历史整套运行的随机状态。

|组|计算内容|输入条件|
|---|---|---|
|A|上游原生子用例|直接生成 FP16 标准高斯操作数，单份参考|
|B|项目自比较，独立 MatMul|复用 A 的两块张量|
|C|增加分拆、潜变量 RMSNorm 与拼接|复用 A 的两块张量|
|D|增加反向传播|复用 A 的两块张量|
|E|完整 MLA 投影，增加输入 RMSNorm|复用 A 的原始输入及权重，归一化后参与投影|
|F|完整 MLA 投影|使用 unit 初始化，seed 2123 对应 M01|

B–F 沿用项目的参考仲裁和张量比较，D–F 共用上游梯度。每组采用相同步数以控制目标投影执行次数，单独统计参考阶段。A 的计时包含数据准备和建参考，不能直接与 B–F 的测量时间比较。每卡使用单独的新输出目录。

```bash
python3 -m sdc_lab.mla_bridge --device "$D" --label "$LABEL" --output "$OUT" --steps 2100 --seed 2123
python3 analyze.py --bridge --reference "$REF" --target "$TARGET" --output "$RESULTS"
```

冒烟用 `--steps 3`。第二轮用 `--seed 2136 --reverse`，在 A 之后反序执行。仅配对同轮报告，目标卡未通过自检时保留分组证据，不判定横向结果。若 A 未复现历史差异，无法推断哪一步改变了故障触发条件。

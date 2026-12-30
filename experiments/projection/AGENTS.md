# projection · 投影层与迁移对照

先执行[通用检查](../../AGENTS.md)，在仓库根目录运行命令。只执行受托阶段，结束后按根任务单生成离线 HTML。 [实验说明](README.md)

若用户要求验证投影层实验，按 [Block 任务单](../block/AGENTS.md) 的通用流程构造 probe，设置 `models=(all)`，先用 `selection=(--suite projection)`，再独立用 `selection=(--suite transfer)`。分别运行并保留两套报告。仅要求其中一套时只跑该套。每套在各张指定卡上采用相同计划，避免用 `--duration` 截断。两套独立判读，一套发现异常仍保留另一套的验证机会。仅在用户指定基准且同套双方完整 PASS 时进行横向比较。

- projection 共 16 组，冒烟 48 步，默认计时 8 分钟。按子图、tokens、hidden、width、precision、profile、seed 汇报首错与检查点。区分 FFN 的 gate_up、swiglu、down、out 以及 MLA 拆分前的 kv。
- transfer 共 11 组，冒烟 33 步，默认计时 5 分 30 秒。分开汇报 linear_probe 4 组和 swiglu_block、ffn_block 共 7 组。只有前者出错时，结论为独立 MatMul 对照命中，模型子图未复现。核对 sigma3、sigma8 两对子图的 Down 权重摘要。HF32 用 float32 存储，不与 FP32 跨组判错。
- 上游算子级对照只在用户委托时另跑。根据实际加载的配置核实 M/K/N、dtype、pattern，不能只按用例编号反推。对照已知好卡和故障卡时，记录每套首个异常的耗时、异常组数、参考失败组数、异常步数及总步数。无需把原始日志发到仓库。

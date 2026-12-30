# 实验七 · MLA 前向调度

同一张卡、相同输入下，改变投影、后处理和校验的执行顺序。研究哪种调度能将单独投影观察到的异常带到 MLA 前向子图。使用已有的 PyTorch 昇腾环境即可，不依赖 NPU-Burn 安装包。

每轮默认运行四套配置，每套均为 8192 tokens、输出宽度 576。每套固定一对输入和权重，重复计算。每组独立建立参考。可用 `--case` 单选配置。

|配置|精度|隐藏宽度|输入、权重|
|---|---|---:|---|
|control|FP16|12288|按实验六的直接初始化顺序生成标准高斯操作数|
|model|FP16|12288|使用项目 MLA 的 normal 初始化，输入先做 RMSNorm，权重标准差为隐藏宽度平方根的倒数|
|bf16|BF16|12288|同 model，改变精度|
|edge|BF16|12289|同 bf16，在原始输入和权重上扩展一列和一行，再归一化输入|

输入归一化在计时前完成。A 只校验独立投影 KV，作为对照单独报告。B–F 每份都检查 kv、kv_norm、rope_input 和拼接输出 out。每批是多次独立前向，保留原始矩阵形状，末批不足 16 份也全部比较。

|组|计算顺序|校验|
|---|---|---|
|A|仅投影|独立流逐份，队列深度 10|
|B|投影后立即拆分、RMSNorm 和拼接|逐份同步|
|C|同 B|独立流逐份，队列深度 10|
|D|连续完成 16 个 B 前向|整批同步|
|E|连续投影 16 次，再依次完成各自的后处理|整批同步|
|F|同 E|独立流整批，队列深度 2 批|

每张卡在同一版本下运行。D 是逻辑卡号，LABEL 为物理卡标签，OUT 为各卡独立的结果根目录。先用新目录冒烟，再交叉两个种子和两种顺序，最后单独采集时间线。反序翻转全部组次，包含配置顺序。

```bash
run=("${PY:-python3}" -B -m sdc_lab.mla_schedule --device "$D" --label "$LABEL")
"${run[@]}" --output "$OUT/smoke" --steps 36
"${run[@]}" --output "$OUT/f1" --steps 2100 --seed 2123
"${run[@]}" --output "$OUT/r2" --steps 2100 --seed 2136 --reverse
"${run[@]}" --output "$OUT/r1" --steps 2100 --seed 2123 --reverse
"${run[@]}" --output "$OUT/f2" --steps 2100 --seed 2136
"${run[@]}" --output "$OUT/timing" --steps 96 --profile
```

逐阶段保存 schedule.json。自检退出 0 表示 PASS，2 表示 MISMATCH，3 表示至少一组无法建立参考。每步多键异常只计一步。参考异常与测量异常分开，跳过组不计入测量分母。分析时把 REF、TARGET 指向两张卡的结果根目录。

```bash
python3 analyze.py --schedule --reference "$REF/f1" --target "$TARGET/f1"
python3 analyze.py --schedule-matrix --reference "$REF" --target "$TARGET"
python3 analyze.py --schedule --reference "$REF/timing" --target "$TARGET/timing"
```

四轮汇总逐配置列出每组相对 B 新增和漏掉的命中轮，只比较两组均完成测量的同一轮。先看 B/C 的逐份异步、D/E 的投影重排，再看 E/F 的整批异步。输出地址复用与执行顺序可能同时变化，需要结合实际地址数和投影间隙解释。目标自检异常时仍保留组内证据，横向结果为 INCONCLUSIVE。四轮用于研究本卡复现情况，不估计整个卡群的检出率。

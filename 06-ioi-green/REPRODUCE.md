# 复现第六阶段

## 只核对归档数据

在解压后的 06-ioi-green 目录运行以下命令。需要 Python 3.10 以上和 NumPy，无需 GPU 或模型权重。

```bash
python tools/verify.py
```

程序检查 checksums.sha256 中的原始记录、掩码、题目、参考预测和分词文件，重算掩码连通性、正确数、逐题预测对齐、吞吐和能耗内部一致性，重新生成 results 下三个 CSV 及 comparison.svg。预期输出包含 21 records、15 comparisons。该流程无法从历史结果重新测出 GPU 时间。

## 使用 GPU 重跑

历史实测使用 AutoDL 的 RTX 4080 SUPER，PyTorch 2.12.1+cu130，FP32，关闭矩阵乘法 TF32 和 KV 缓存。建议在单卡 Linux、Python 3.11 环境中使用兼容的 CUDA PyTorch。避免其他任务占用同一张卡。

1. 准备本地 GPT-2 small 的 config.json 及 model.safetensors 或 pytorch_model.bin。权重不随包分发。若使用 bin 文件，建议 PyTorch 2.6 以上。
2. 从 experiment 目录打开 run.ipynb。将第一格的 model 改成本机路径或设置 GPT2_DIR。默认查找 06-ioi-green/models/gpt2。首格检查当前环境，缺少依赖时会联网创建独立虚拟环境，复用当前 CUDA PyTorch。
3. 第 2 节先测 8 题再测 256 题。完整检查的 aligned、full_reference、mask_reference 应均为 256。若不一致，先核对权重、分词器与题序。第 3 节运行主实验，第 4 节设置 RUN_B=True 后运行补充复测。

命令行替代方法如下。在安装好 CUDA PyTorch 的专用环境中从项目目录执行。

```bash
python -m pip install -r requirements.txt
cd experiment
export GPT2_DIR="/path/to/gpt2"
python routes.py
python compare.py "$GPT2_DIR" --smoke
python compare.py "$GPT2_DIR"
python benchmark.py "$GPT2_DIR"
python benchmark.py "$GPT2_DIR" --recheck
```

主实验和补充复测分别在 experiment 下生成 green_results.zip 和 recheck_results.zip，均含 CSV 与逐题 JSON。重跑会覆盖同目录同名输出，需多次运行时先另存。results/raw 不会被修改。脚本统一了两轮的运行入口与结果打包方式，B 轮归档为同任务记录摘录，保留所选组的全部原始测量值和预测。不要将本机权重上传到仓库。

## 数据对应关系

- results/raw/comparison_direct_25_256.json 为预测等价性预检查。计时使用固定输入批次，单独保留。
- results/raw/green_results.json 为 A 轮，顺序为 full、masked、routed、hf。
- results/raw/recheck_results.json 和同名 CSV 为 B 轮，顺序为 full、routed、hf。两轮的运行顺序不同，没有控制所有温度、频率或系统负载波动。
- 完整模型对应 full，直接掩码对应 masked，矩阵路由对应 routed，部署参考对应 hf。
- metrics.csv 的 first 和 correct 分别为第一步与整题答对数。accuracy 为整题正确比例。每题都用自己的第一个生成 token 作为第二步输入。
- ms 为每批双步生成延迟 P50。预热 12 批后，吞吐与能耗测试至少 5 秒并覆盖全套题目，另用 CUDA Event 测 30 批延迟。计时排除加载、导出与分词。throughput 为每秒题数。原记录 samples 包括重复处理的输入，不表示新增题目。
- joules 为整卡累计能量差除以处理题数，未扣除待机功率。历史两轮均为 NVML counter。新设备回退到 power 时采用功率积分估计，读不到则留空。joules_correct 用每题能耗除以整套题准确率估算，正确率为零时为空。MiB 为 PyTorch 峰值已分配显存。
- changes.csv 中 accuracy_delta_pp 为路由准确率减基线准确率的百分点差。其他列按 100 × (路由值 / 同轮同批量基线值 − 1) 计算。paired.csv 按测试文件顺序列出 256 题的正确答案和预测 token ID，配对编号用于关联两道交换姓氏的题。

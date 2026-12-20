# GreenCircuit 第一阶段 · IOI 子图开销评估

本实验用 GPT-2 small 和三张已选出的 IOI 电路，考察相同电路采用不同实现时的推理开销。Notebook 恢复原始节点与边掩码，导出可以独立运行的裁剪模型，核对导出前后的输出，再测量前向延迟、吞吐、显存和板卡功耗。GPT-2 small 的预训练权重在此阶段保持冻结。

## 怎么复现

1. 安装支持 CUDA 的 PyTorch，并让 Jupyter 使用这个 Python 环境。下载或克隆 OASR 源码，保留其中的 `circuit_discovery` 目录。 [OASR 源码](https://github.com/TonyXiChen/OASR)
2. 在包含 `OASR` 文件夹的目录运行以下命令。若 OASR 在别处，把命令中的路径换成自己的。

   ```bash
   python -m pip install -e "./OASR[notebook]" pandas
   python -m zipfile -e OASR/circuit_discovery/datasets.zip OASR/circuit_discovery
   ```

3. 在 Jupyter 打开 [01-evaluate_ioi_cost.ipynb](01-evaluate_ioi_cost.ipynb)。若内核当前目录在别处，把第一格的 `PACKAGE_DIR` 指向 `01-ioi-cost`。如未找到 OASR 或数据，分别填写 `OASR_ROOT` 和 `IOI_DATASET_DIR`。默认从公开模型仓库加载 GPT-2 small。已有 OASR 格式的 `gpt2_small_oasr_base_weights.pt` 时，可以填写 `LOCAL_BASE_WEIGHTS` 离线复用。 [GPT-2 small 模型](https://huggingface.co/openai-community/gpt2)
4. 保持 `MODE = "smoke"` 从头运行，先检查三张子图能否导出、少量测试题能否评分、开销 CSV 能否生成。再改为 `MODE = "formal"` 从头运行，使用三张图和全部正式测量配置。正式版的持续测试环节至少需要 65 分钟，此外还要测准确率、延迟并导出权重。每次从加载模型开始运行会创建一个新的 `runs/` 子目录，保存导出的权重、准确率和开销结果。给权重与临时文件预留数 GB 磁盘空间。

**复现时请使用本目录的掩码。** [ioi_v3_masks.json](assets/ioi_v3_masks.json) 保存了历史正式测量中三张子图的节点和边门控，分别保留 1,771、1,788、1,819 条边。OASR 公开的同名电路来自其他运行，替换后测到的是不同的子图。导出时逐张比较原掩码与裁剪模型的全词表 logits，准确率环节再核对 IOI 最后一位的正确人名和干扰人名。

## 实验设置

- 数据使用 OASR 原始 IOI，按 5,000 道训练题、1,000 道测试题划分，划分种子为 42。本阶段从已找出的子图开始，准确率使用测试集，开销使用首批测试题中的相同输入。
- 测量包含完整模型、原掩码、缓存 GPU 掩码、裁剪版、批量 Q/K/V 路由裁剪版。测量输入整段前向和全词表投影，未覆盖 KV cache 逐 token 解码。本阶段覆盖单 token IOI。
- 正式配置为 FP32、输入长度 20、批大小 1、8、32。每种配置测 10 轮，每轮预热 15 次、测 50 次延迟，再持续运行至少 10 秒估计吞吐和板卡能耗。如环境不能采集 `nvidia-smi` 遥测，相关指标留空。

## 历史结果

以下是 RTX 5090 上批大小 32 时，完整模型及 `seed_42` 电路的五种运行结果。

| 实现 | CUDA p50 延迟（ms/批） | 持续吞吐（样本/秒） | 估计板卡能耗（J/样本） |
| --- | ---: | ---: | ---: |
| 完整 GPT-2 small | 15.68 | 2,079 | 0.241 |
| 原掩码 | 446.54 | 71 | 1.969 |
| 缓存 GPU 掩码 | 26.63 | 1,213 | 0.460 |
| 裁剪版 | 14.90 | 2,207 | 0.177 |
| 批量 Q/K/V 路由裁剪版 | 9.50 | 3,402 | 0.154 |

同一张 `seed_42` 电路只通过掩码执行时开销较高，导出裁剪权重并批量计算 Q/K/V 路由后，前向延迟和估计板卡能耗均下降。能耗估算来自持续窗口内的 GPU 板卡功率采样，整机耗电和部署环境的碳排放需要另行测量。具体延迟和吞吐会随硬件、驱动和 PyTorch 版本变化。

- [正式汇总 CSV，39 行](results/oasr_cost_benchmark_v3.csv)
- [正式逐轮 CSV，390 行](results/oasr_cost_benchmark_v3_rounds.csv)

## 文件

| 文件 | 用途 |
| --- | --- |
| [01-evaluate_ioi_cost.ipynb](01-evaluate_ioi_cost.ipynb) | 一次运行串起加载、导出、准确率和开销评测 |
| [export_pruned_gpt2.py](export_pruned_gpt2.py) | 生成裁剪权重并加载裁剪模型 |
| [oasr_qkv_ab.py](oasr_qkv_ab.py) | 批量 Q/K/V 路由实现 |
| [benchmark_inputs.py](benchmark_inputs.py) | 定位依赖，加载 IOI 数据、基座模型和原始掩码 |
| [assets/ioi_v3_masks.json](assets/ioi_v3_masks.json) | 三张正式实验电路的节点与边掩码 |
| [results/](results/) | RTX 5090 正式测量归档 |

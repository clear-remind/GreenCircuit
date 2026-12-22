# GreenCircuit 第三阶段 · IOI 子图的 PSO 搜索

本阶段冻结 GPT‑2 small 的权重，把每条计算边的开关作为搜索变量。使用标准 IOI 单 token 二选一任务，以正确和错误候选人名的 logits 计算交叉熵，再用独立测试题评估最终子图。两组恢复实验从同一张 OASR 参考子图构造扰动图，用相同起点和提案预算比较粒子群优化（PSO）与随机换边。

## 实验入口与历史结果

| 实验 | Notebook | 原始汇总 |
| --- | --- | --- |
| 较轻扰动后恢复 | [recovery-mild](recovery-mild/run.ipynb) | [summary_formal.json](recovery-mild/results/summary_formal.json) |
| 起点开发准确率不超过 70% | [recovery-70](recovery-70/run.ipynb) | [summary_formal.json](recovery-70/results/summary_formal.json) |
| 从完整模型出发粗剪 | [prune-from-full](prune-from-full/run.ipynb) | [summary_formal.json](prune-from-full/results/summary_formal.json) |

| 实验 | 起点测试准确率 | PSO 测试准确率 | 随机换边测试准确率 | PSO 保留边数 |
| --- | ---: | ---: | ---: | ---: |
| 较轻扰动后恢复 | 91.2% | 99.9% | 91.9% | 1,557 |
| 起点开发准确率不超过 70% | 69.2% | 90.1% | 85.2% | 1,274 |
| 从完整模型出发粗剪 | 100.0% | 80.1% | — | 21,342 |

前两组以种子 42 运行，分别以 16 个粒子更新 24 轮，PSO 与随机换边每组均提出 400 张候选图。表中的起点是按开发集选出的最佳初始图在 1,000 道测试题上的成绩。较重扰动的 70% 门槛依据 5,000 道开发题。粗剪实验从 32,491 条边出发，目标是约 2,000 条边。粗剪结束时保留 21,342 条边，未得到符合进入局部搜索条件的初始子图。

## 复现

1. 上传整个 `03-ioi-pso` 目录。从所选实验的子目录打开 `run.ipynb`，在 AutoDL 或其他环境选择已有 CUDA PyTorch 的 Jupyter 内核。每组实验使用新内核，确保载入同目录 `pack/` 里的模块。
2. 第一格默认 `MODE = "smoke"`，按顺序运行。若 Jupyter 在其他目录启动，可以设置 `WORKSPACE_DIR` 为对应实验子目录。首次运行按 Notebook 提示补齐依赖。已有 GPT‑2 small 权重时，共用一个本地模型路径并填入 `MODEL_DIR`。选择下载时，可使用 Notebook 里的 `MODEL_SOURCE` 配置。 [GPT‑2 模型](https://huggingface.co/openai-community/gpt2)
3. 切换 `MODE = "formal"` 后，从第一格重跑正式实验。70% 起点实验默认从历史汇总读取正式运行使用的 16 张掩码，并用当前模型重新检查其开发集成绩。要从头筛选起点，将第一格的 `USE_ARCHIVED_STARTS` 设为 `False`。
4. 每组 Notebook 在自身子目录下创建 `gpt2_ioi_pso_*_results/`，保存新运行的配置、掩码和评测数据。历史正式汇总在各子目录的 `results/`。

正式实验随附 6,000 道 OASR IOI 题，按 5,000 道开发题和 1,000 道独立测试题分开。各子目录的 `pack/` 由对应原始评测包解出，保留代码、数据和逐文件 SHA-256 清单。恢复实验的参考边来自已保存的 OASR 电路。 [OASR 源码与数据](https://github.com/TonyXiChen/OASR)

## 算力和运行记录

Notebook 按 AutoDL CUDA GPU 环境配置。两组恢复实验的正式归档中，PSO 单次搜索约用 267 秒，随机换边约用 267 秒。这里采用原始记录中的 `search_seconds`，初始化、全量复评和独立测试各有单独阶段。具体 GPU 型号可从 Notebook 的环境检查单元格输出记录。

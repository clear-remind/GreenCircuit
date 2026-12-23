# GreenCircuit 第四阶段 · 双 token 共享子图

本阶段冻结 GPT-2 Small 和 Pythia-160M 的模型权重，训练一张由两个输出位置共用的连通子图。全名 IOI 连续生成名字和姓氏，反意疑问句连续生成助动词和代词。测试两步均从全词表贪心生成，第二步接模型实际生成的第一个 token。

![全名 IOI 和反意疑问句两步全对率](results.png)

## 复核报告中的十组对照

在本目录运行 Python 3.9 或以上版本。复核预测只需标准库。

```bash
python check_results.py --all
```

脚本按题对齐完整模型与子图，比较 `target_ids` 与 `generated_ids` 的两个 token，再核对 [counts.csv](counts.csv) 中的整题正确数和共同正确数。[prediction_files.json](prediction_files.json) 给出每组所用的原始预测文件。只查看表中计数时，运行 `python check_results.py`。

| 字段 | 含义 |
| --- | --- |
| case、run_id | 表中的对照编号与原实验运行编号 |
| budget_pct | 子图保留的候选边比例，取近似值 |
| n、full_correct、mask_correct | 总题数、完整模型答对数、子图答对数 |
| retained | 完整模型和子图共同答对的题数 |

例如，新姓名的 25% 子图答对 197/256 道，完整模型答对 109/256 道。两者共同答对 86 道，因而子图保留原正确题的 86/109。

## 用 Notebook 复跑

从对应目录打开 Notebook。按照首格设置模型路径和设备，先运行 `smoke`，再切换至 `formal`。新姓名 Notebook 直接读取三个已训练掩码做推理。GPU 实验需有可用 CUDA 的 PyTorch。Pythia 全名 IOI 与反意疑问句使用各自源码子目录中的 `requirements.txt`，原结果记录为 PyTorch 2.8.0+cu128。

| 实验 | Notebook 目录 | 正式边预算及模型设置 |
| --- | --- | --- |
| 全名 IOI 共享子图训练 | [ioi_train](reproduce/ioi_train/) | `EDGE_BUDGET` 依次为 8123、4061、1949。填写 GPT-2 Small 的 `MODEL_DIR`。源码 ZIP 与 Notebook 放在同一目录。 |
| 新姓名测试 | [ioi_new_names](reproduce/ioi_new_names/) | 填写训练时使用的 GPT-2 Small `MODEL_DIR`。同行 ZIP 已含三张固定掩码和新姓名题。 |
| Pythia-160M 全名 IOI | [ioi_pythia](reproduce/ioi_pythia/) | `EDGE_BUDGET = 8087`，`RUN_UNION = False`。填写 Pythia-160M 的 `MODEL_PATH`，或由 Notebook 获取公共模型。使用与 GPT-2 Small 相同的新姓名测试题。 |
| GPT-2 Small 反意疑问句 | [tag_gpt2](reproduce/tag_gpt2/) | `EDGE_BUDGET = 8123`。原始运行使用 OASR 项目中的 GPT-2 Small 权重，填写 `MODEL_PATH`。 |
| Pythia-160M 反意疑问句 | [tag_pythia](reproduce/tag_pythia/) | `EDGE_BUDGET = 8087` 或 `16174`。填写 Pythia-160M 的 `MODEL_PATH`，或由 Notebook 获取公共模型。 |

原始输出按运行编号保存在 [runs](runs/) 下。配置记录含模型来源信息。Pythia 全名 IOI 和反意疑问句的 `settings.json` 记录权重和数据的校验值。全名 IOI 的原测试提供了生成后的数据划分，新姓名数据和掩码与运行记录中的校验值一致。

归档包含 Notebook、源码、分词文件、数据、二值掩码、评测结果和训练日志。完整模型权重需要自行准备。整理时清除了 Notebook 的历史输出，归档配置中的本机模型路径已改为示例路径。

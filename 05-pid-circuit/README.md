# GreenCircuit 05 · Qwen3-8B PID 共享子图

本目录包含正式运行 `formal-df45fea92ee6` 和 40 题验证复测 `pid_recheck40_df45fea92ee6_20261223_170439_744003`。完整模型、通过解子图和成对子图分别通过 33、31、31 道独立测试题，共 80 题。三组各生成一次，按相同题号和随机种子比较。

## 在 CPU 上复核已生成的答案

进入本目录，在 Python 3.10 或更高版本下运行以下命令。只依赖标准库，无需模型权重。

```bash
python check_results.py
```

脚本核对数据包、数据划分、对象编号和逐题种子，用原仿真器重新解析并判定 240 条测试输出及 160 条验证输出。它会核对各条记录的解析、通过与失败原因，并打印分项通过数。任何不一致都会触发异常。

| 配置 | 一阶通过 | 二阶通过 | 总通过 | 可解析 |
| --- | ---: | ---: | ---: | ---: |
| 完整模型 | 16/40 | 17/40 | 33/80 | 80/80 |
| 通过解组 | 10/40 | 21/40 | 31/80 | 80/80 |
| 成对组 | 11/40 | 20/40 | 31/80 | 65/80 |

## 在 GPU 上重新训练与生成

1. 使用支持 BF16 的 CUDA GPU 和已安装相应 PyTorch 的 Jupyter 内核。原训练峰值预留显存约 20.15 GiB。安装其余依赖后重启内核。

   ```bash
   python -m pip install "transformers==4.57.6" "accelerate>=1.2,<2" safetensors numpy packaging
   ```

2. 从本目录打开 [实验 Notebook](Qwen3_8B_PID共享通路.ipynb)。保留同目录的 `pid_mask_pack.zip` 原文件。填写 `MODEL_DIR` 指向包含配置、分词器和权重的 Qwen3-8B 目录，或将 `MODEL_SOURCE` 设置为 `huggingface` 获取模型。模型权重另行准备。
3. 首格已按归档正式配置设为 `MODE = "formal"`、`EDGE_FRACTION = 0.90`。可先用 `smoke` 检查流程，再切回正式设置从头运行。正式实验训练两轮，每轮用 8 道题选图，完整模型和两张选中掩码各评测 80 题。采样温度 0.7，top-p 0.8，top-k 20，最多生成 96 个 token。环境差异可能引起采样变化。
4. 如需复测历史掩码，执行到 Notebook 第 3 节完成模型加载，在新单元格执行 `%run -i pid_recheck40.py`。此脚本使用归档运行的关闭边列表，复测通过解组第 1、2 轮及成对组第 2 轮。成对组第 1 轮另行重训，见 [补跑数据](results/paired_epoch1_rerun/)。复现时从头运行 Notebook 至第 3 节，在新单元格执行下方代码。原始复测的三组通过数依次为 20、18、18，分母各为 40。

```python
from tempfile import mkdtemp
out = Path(mkdtemp(prefix="paired_epoch1_", dir=workspace))
cfg = dict(config, epochs=1, val_cases_per_epoch=40)
cases = prepare_evaluation(splits["validation"], tokenizer, max_tokens=cfg["max_prompt_tokens"])
mask, training = train_masks(backend, train_cases, cfg, out, paired=True)
report = evaluate(backend, tokenizer, cases, mask, cfg, label="补跑", draws=1, output=out / "paired_1.json")
print(out, report["metrics"])
```

## 文件与数据来源

- [正式结果](results/formal/)含掩码、逐轮日志、配置及逐题预测。配置中的本机模型路径已替换为示例路径。训练中间检查点未随包分发。
- [验证复测](results/recheck40/)含三张掩码、逐题结果及原 8 题编号。
- [源码](source/)供浏览和 CPU 复核。Notebook 自动解压原始 ZIP 中的同版代码和数据。训练、验证、测试分别为 160、40、80 题。直接复跑使用包内划分，无需再生成数据。
- 数据来自 Zhoupeng Shou、Xiaodong Hong、Congjing Ren、Jingdai Wang、Yongrong Yang、Zuwei Liao 的 [LLMPIDTuner Balanced SFT Dataset v1.0.0](https://doi.org/10.5281/zenodo.21669697)，按 [CC BY-NC 4.0](source/data/LICENSE-DATA) 使用。本实验对对象分层抽样，将历史通过解和失败解规范化后重新仿真，构建训练配对，测试保留题面与对象。详见[数据清单](source/data/manifest.json)。仿真器按原实验包中 [pid_evaluation.py](source/pid_evaluation.py) 所列论文和参考项目实现。

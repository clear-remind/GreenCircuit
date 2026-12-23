# GPT‑2 Small 两 token 反意疑问句数据集

给定一个英文否定陈述句，任务是生成标准反意疑问句的两个词。第一个词是肯定助动词，第二个词是指向主句主语的代词。评分时连续从 GPT‑2 的全词表生成两个 token，两个都正确才算整题正确。句末问号只出现在示例里。

例如，下面两道训练题属于同一组。两道题保留相同的干扰名词 `cyclist`，主语的单复数变化会带动两个输出词变化。

| 待补全句 | 答案 | GPT‑2 token ID |
| --- | --- | --- |
| The grandfather across from the cyclist doesn't work in this building, | ` does` + ` he` | `[857, 339]` |
| The grandfathers across from the cyclist don't work in this building, | ` do` + ` they` | `[466, 484]` |

## 数据划分

| 文件 | 题数 | 单复数对照组 | 主语词元 | 干扰名词词元 |
| --- | ---: | ---: | ---: | ---: |
| `train.jsonl` | 1024 | 512 | 20 | 12 |
| `validation.jsonl` | 256 | 128 | 16 | 8 |
| `test.jsonl` | 256 | 128 | 16 | 8 |

三个集合共享语法结构，使用互不重叠的主语词元、干扰名词词元和谓语短语。每个对照组完整放进一个集合。每个集合的主语单复数各占一半，14 个助动词词形都有覆盖。`manifest.json` 包含每种词形的题数和文件校验值。

## 固定示例

`demonstrations.json` 单独记录 14 条示例，每种词形一条。覆盖 `is / are / was / were`、`has / have / had`、`do / does / did`、`can / could`、`will / would`。所有题共享这一段固定前缀，示例独立于三个集合的题目计数。每条正式题的 `prompt` 和 `prompt_ids` 已经包含这个前缀。

## 数据字段

| 字段 | 内容 |
| --- | --- |
| `id`、`split`、`pair_id` | 样本编号、所属集合和成对评分用的组编号 |
| `prompt_body` | 某道题的英文原句，停在最后的逗号 |
| `prompt`、`prompt_ids` | 带固定示例的完整输入及其 GPT‑2 token ID |
| `answer`、`target_ids` | 带前导空格的标准续写及对应的两个 token ID |
| `auxiliary`、`pronoun` | 标准答案的两个词 |
| `lemma`、`number`、`distractor_lemma`、`distractor_number` | 主语和干扰名词的词元及单复数 |

比较完整模型和子图时，使用同一份 `prompt_ids`。第二步接在模型实际生成的第一个 token 后面。可以同时报告整题全对率和对照组两题全对率。

## 完整 GPT‑2 Small 验证结果

用本地 OASR 项目里的 GPT‑2 Small 完整模型，在固定示例顺序下评估了 256 道验证题。首个 token 正确 105 题，两 token 全对 103 题（40.23%），两道都对的单复数对照有 39/128 组（30.47%）。`are`、`could`、`do`、`does`、`have` 在此设置下的整题准确率均为 0%。分项结果见 `gpt2_small_validation.json`。测试集留待正式评估。

## 复现

数据用人工编写的英文词表和句型生成。使用本地的 GPT‑2 `vocab.json` 和 `merges.txt`，安装 `tokenizers` 后运行以下命令，即可在指定目录重新生成。

```text
python build_dataset.py --tokenizer-dir PATH_TO_GPT2_TOKENIZER --output-dir PATH_TO_OUTPUT
```

生成器会验证提示与答案的分词边界，并检查集合间的正文、主语、干扰名词和谓语短语重叠。两个目标 token 各自对应一个完整的助动词或代词。

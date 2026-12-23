"""从汇总计数复算准确率，或在提供两份预测文件时逐题核验。"""
import argparse
import csv
import json
from pathlib import Path


def read_predictions(path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        obj = json.loads(text)
        rows = obj["records"] if isinstance(obj, dict) else obj
    by_question = {}
    for row in rows:
        key = row.get("prompt") or row.get("id")
        if key is None:
            key = row.get("example_index")
        if key is None or key in by_question:
            raise ValueError(f"{path} 题目键缺失或重复，{key!r}")
        gold = row.get("target_ids")
        pred = row.get("generated_ids")
        if gold is not None and pred is not None:
            if len(gold) != 2 or len(pred) != 2:
                raise ValueError(f"{path} 需要两个 token，题目 {key!r}")
            correct = pred == gold
            if "pair_correct" in row and row["pair_correct"] != correct:
                raise ValueError(f"{path} 的 pair_correct 与 token 不符，题目 {key!r}")
        else:
            correct = row["pair_correct"]
            if not isinstance(correct, bool):
                raise ValueError(f"{path} 的 pair_correct 无效，题目 {key!r}")
        by_question[key] = (gold, bool(correct))
    return by_question


def recount(full_path, mask_path):
    full = read_predictions(full_path)
    mask = read_predictions(mask_path)
    if full.keys() != mask.keys() or not full:
        raise ValueError("完整模型和子图的题目集合不一致或为空。")
    full_hits, mask_hits = set(), set()
    for key, (gold, correct) in full.items():
        if gold != mask[key][0]:
            raise ValueError(f"标准答案不一致，题目 {key!r}")
        if correct:
            full_hits.add(key)
        if mask[key][1]:
            mask_hits.add(key)
    return len(full), len(full_hits), len(mask_hits), len(full_hits & mask_hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--all", action="store_true",
                        help="用随附的原始逐题预测复算全部对照")
    inputs.add_argument("--check", nargs=3, metavar=("CASE", "FULL", "MASK"),
                        help="按 counts.csv 的 case 编号复核两份预测文件")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with (root / "counts.csv").open(encoding="utf-8-sig", newline="") as f:
        cases = {row["case"]: row for row in csv.DictReader(f)}
    prediction_paths = {}
    if args.all:
        manifest = json.loads((root / "prediction_files.json").read_text(encoding="utf-8"))
        if manifest.keys() != cases.keys():
            raise ValueError("预测文件清单与汇总表的实验编号不一致。")
        prediction_paths = {key: tuple(root / path for path in pair)
                            for key, pair in manifest.items()}
    elif args.check:
        key, full_path, mask_path = args.check
        if key not in cases:
            parser.error("未知 case，可用值为 " + ", ".join(cases))
        cases = {key: cases[key]}
        prediction_paths[key] = (Path(full_path), Path(mask_path))
    print("实验编号 | 完整模型 | 子图 | 变化（百分点） | 原正确题保留率 | 新增 | 丢失")
    for key, row in cases.items():
        n, full, mask = (int(row[k]) for k in ("n", "full_correct", "mask_correct"))
        retained = int(row["retained"]) if row["retained"] else None
        if key in prediction_paths:
            actual = recount(*prediction_paths[key])
            expected = (n, full, mask, retained)
            if any(a != e for a, e in zip(actual, expected) if e is not None):
                raise ValueError(f"记录与复算不一致，记录 {expected}，复算 {actual}")
            retained = actual[3]
        if not (0 < full <= n and 0 <= mask <= n):
            raise ValueError(f"{key} 计数越界")
        extra = "— | — | —"
        if retained is not None:
            if not max(0, full + mask - n) <= retained <= min(full, mask):
                raise ValueError(f"{key} 共同答对数与两组计数不相容")
            extra = f"{retained / full:.1%} | {mask - retained} | {full - retained}"
        print(f"{key} | {full/n:.1%} | {mask/n:.1%} | {(mask-full)*100/n:+.1f} | {extra}")


if __name__ == "__main__":
    main()

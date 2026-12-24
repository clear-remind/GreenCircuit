"""Re-evaluate archived completions without loading model weights."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from source.pid_evaluation import evaluate_pid

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT / "results" / "formal"
RECHECK = ROOT / "results" / "recheck40"


def read_json(path):
    return json.loads(path.read_bytes())


def cases_by_id(rows):
    cases = {row["id"]: row for row in rows}
    if len(cases) != len(rows):
        raise ValueError("发现重复题号")
    return cases


def load_data():
    config = read_json(FORMAL / "settings.json")
    archive = ROOT / "pid_mask_pack.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != config["pack_sha256"]:
        raise ValueError("数据包与正式实验不匹配")
    splits = {}
    with ZipFile(archive) as z:
        if z.read("pid_mask_pack/pid_evaluation.py") != (ROOT / "source/pid_evaluation.py").read_bytes():
            raise ValueError("仿真器与正式版本不匹配")
        for name, digest in config["data"].items():
            data = z.read(f"pid_mask_pack/data/{name}.jsonl")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} 校验失败")
            splits[name] = cases_by_id([json.loads(line) for line in data.splitlines()])
    plant_ids = [r["plant_id"] for split in splits.values() for r in split.values()]
    if len(plant_ids) != len(set(plant_ids)):
        raise ValueError("存在重复被控对象")
    return splits


def verify(path, cases, seeds):
    report = read_json(path)
    rows = cases_by_id(report["records"])
    if rows.keys() != cases.keys():
        raise ValueError(f"{path.name} 题号不匹配")
    passed = set()
    parsed = 0
    for key, case in cases.items():
        row = rows[key]
        if (row["plant_id"] != case["plant_id"]
                or row["plant_type"] != case["plant"]["plant_type"]
                or row["seed"] != seeds.setdefault(key, row["seed"])):
            raise ValueError(f"{key} 对象或种子不一致")
        result = evaluate_pid(row["completion"], case["plant"])
        for field in ("parsed", "accepted", "failure_reason"):
            if result[field] != row["evaluation"][field]:
                raise ValueError(f"{path.name} {key} {field} 判定不一致")
        parsed += result["parsed"]
        if result["accepted"]:
            passed.add(key)
    metrics = report["metrics"]
    if (parsed, len(passed)) != (metrics["parsed"], metrics["passed"]):
        raise ValueError(f"{path.name} 汇总不一致")
    counts = []
    for order in ("first_order", "second_order"):
        group = {key for key, r in cases.items() if r["plant"]["plant_type"] == order}
        hits = len(passed & group)
        if hits != metrics["by_plant_type"][order]["passed"]:
            raise ValueError(f"{path.name} 分组汇总不一致")
        counts.append(f"{hits}/{len(group)}")
    print(f"{path.stem:<15}  {parsed}/{len(cases)}    {counts[0]}    {counts[1]}    {len(passed)}/{len(cases)}")
    return passed


def main():
    splits = load_data()
    seeds = {}
    print("独立测试          解析     一阶     二阶     总通过")
    full = verify(FORMAL / "test_full.json", splits["test"], seeds)
    for method in ("positive", "paired"):
        hits = verify(FORMAL / f"test_{method}.json", splits["test"], seeds)
        print(f"  保留 {len(full & hits)}，新增 {len(hits - full)}，丢失 {len(full - hits)}")
    print("验证集复测        解析     一阶     二阶     总通过")
    summary = read_json(RECHECK / "summary.json")
    original = set(summary["original_8_ids"])
    rerun = ROOT / "results" / "paired_epoch1_rerun"
    extra = read_json(rerun / "summary.json")
    hits = verify(rerun / "paired_1.json", splits["validation"], seeds)
    if (len(hits & original), len(hits - original)) != (extra["original_8_passed"], extra["other_32_passed"]):
        raise ValueError("成对组第 1 轮补跑统计不一致")
    print(f"  原 8 题通过 {len(hits & original)}，其余 32 题通过 {len(hits - original)}")
    for name, records in summary["results"].items():
        hits = verify(RECHECK / f"{name}.json", splits["validation"], seeds)
        if (len(hits & original), len(hits - original)) != (records["rechecked_8_passes"], records["other_32_passes"]):
            raise ValueError(f"{name} 验证子集计数不一致")
        print(f"  原 8 题通过 {len(hits & original)}，其余 32 题通过 {len(hits - original)}")


if __name__ == "__main__":
    main()

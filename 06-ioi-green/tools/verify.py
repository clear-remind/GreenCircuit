"""Offline checks and tables for the archived stage 6 runs."""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiment"
RAW = ROOT / "results" / "raw"
sys.path.insert(0, str(SRC))
from evaluate_new_names import load_cases, read_json, sha256
from routes import inspect_masks


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate():
    _, cases = load_cases()
    ref = read_json(SRC / "references.json")
    gold = [c["target_ids"] for c in cases]
    mapping = {"full":"baseline", "hf":"baseline", "masked":"direct_25", "routed":"direct_25"}
    check = read_json(RAW / "comparison_direct_25_256.json")
    require(check["aligned"] == check["n"] == len(cases) == 256, "alignment")
    require(sha256(SRC / check["mask"]["file"]) == check["mask"]["sha256"], "mask")
    for key in ("full", "masked", "routed"):
        require(check["predictions"][key] == ref[mapping[key]], key)
    rows = []
    for run, name in (("A","green_results"), ("B","recheck_results")):
        doc = read_json(RAW / (name + ".json"))
        require(doc["precision"]=="FP32" and not doc["cache"] and doc["energy_source"]=="counter", name)
        require(doc["device"]=="NVIDIA GeForce RTX 4080 SUPER", name)
        expected = {"full","routed","hf"} | ({"masked"} if run=="A" else set())
        require(set(doc["results"])==expected, name)
        for key, blocks in doc["results"].items():
            require([b["batch"] for b in blocks] == [1,8,32], key)
            for b in blocks:
                p = b["predictions"]
                correct = sum(a==t for a,t in zip(p,gold,strict=True))
                require(correct==b["correct"] and b["reference_matches"]==256, key)
                require(p==ref[mapping[key]], f"{name} {key} prediction mismatch")
                require(math.isclose(b["samples"]/b["seconds"], b["samples_per_s"]), "throughput")
                require(math.isclose(b["board_W"]/b["samples_per_s"], b["board_J_per_sample"]), "energy")
                first = sum(a[0]==t[0] for a,t in zip(p,gold))
                rows.append(dict(run=run, model=key, batch=b["batch"], correct=correct, first=first,
                                 accuracy=correct/256, ms=b["p50_ms"], throughput=b["samples_per_s"],
                                 joules=b["board_J_per_sample"], MiB=b["peak_allocated_MiB"],
                                 joules_correct=b["board_J_per_sample"]*256/correct if correct else None))
    paired = []
    labels = {(True,True):"均正确", (False,True):"子图纠正",
              (True,False):"子图退步", (False,False):"均错误"}
    for i,c in enumerate(cases):
        a = ref["baseline"][i]
        b = ref["direct_25"][i]
        paired.append(dict(number=i+1, pair=c["pair_id"],prompt=c["prompt"],answer=c["answer"].strip(),
                           gold_ids=str(gold[i]),full_ids=str(a),routed_ids=str(b),
                           result=labels[a==gold[i], b==gold[i]]))
    return rows,paired


def write_table(name, records):
    with (ROOT/"results"/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    for line in (ROOT/"checksums.sha256").read_text().splitlines():
        digest,name=line.split("  ",1)
        require(sha256(ROOT/name)==digest, name+" checksum mismatch")
    inspect_masks()
    rows,paired=validate()
    changes=[]
    for r in rows:
        if r["model"]!="routed":
            continue
        for baseline in rows:
            if (r["run"],r["batch"])!=(baseline["run"],baseline["batch"]):
                continue
            if baseline["model"] not in ("full","masked","hf"):
                continue
            record=dict(run=r["run"],batch=r["batch"],baseline=baseline["model"],
                        accuracy_delta_pp=100*(r["accuracy"]-baseline["accuracy"]))
            for metric in ["ms","joules","throughput","MiB","joules_correct"]:
                record[metric+"_change_pct"]=100*(r[metric]/baseline[metric]-1)
            changes.append(record)
    require(len(rows)==21 and len(changes)==15, "table length")
    write_table("metrics.csv",rows)
    write_table("paired.csv",paired)
    write_table("changes.csv",changes)
    from figure import render
    render()
    from collections import Counter
    print("Checks passed.", len(rows),"records,",len(changes),"comparisons,",Counter(c["result"] for c in paired))


if __name__=="__main__":
    main()

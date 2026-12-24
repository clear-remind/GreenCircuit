"""在原 PID Notebook 中运行 %run -i pid_recheck40.py，复验 formal-df45fea92ee6。"""

from datetime import datetime
import hashlib
import json
from pathlib import Path
from shutil import make_archive

import numpy as np
from IPython.display import FileLink, display


# 取自本次正式实验的原始解码设置。每道题的采样种子由原 evaluate 函数生成。
DECODE_CONFIG = {
    "seed": 42,
    "samples_per_case": 1,
    "decode_temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "max_new_tokens": 96,
    "max_prompt_tokens": 4096,
}
VALIDATION_SHA = "80017c45cfc0da55b135c3eb60555a536fb69926b0a6355a557bb8e9a1f32409"
LABELS = {
    "positive_1": "只用通过解，第 1 轮",
    "positive_2": "只用通过解，第 2 轮",
    "paired_2": "加入失败解，第 2 轮",
}
ORIGINAL_PASSES = {"positive_1": 4, "positive_2": 2, "paired_2": 3}


def recheck_pid_masks(graph, tok, directory):
    from pid_experiment import evaluate, prepare_evaluation, validation_subset, write_json

    source = Path(directory) / "validation.jsonl"
    if hashlib.sha256(source.read_bytes()).hexdigest() != VALIDATION_SHA:
        raise ValueError("验证集与 formal-df45fea92ee6 不一致，请使用原来的 pid_mask_pack.zip。")
    expected_edges = tuple((src, dst) for dst in range(1, 74) for src in range(dst))
    if tuple(graph.edge_keys) != expected_edges:
        raise ValueError("边的编号与原正式实验不符，请使用原版 Qwen3-8B 的 PIDGraph。")

    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    cases = prepare_evaluation(rows, tok, max_tokens=DECODE_CONFIG["max_prompt_tokens"])
    original_ids = {case["id"] for case in validation_subset(cases, 8)}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path.cwd() / f"pid_recheck40_df45fea92ee6_{stamp}"
    output.mkdir()
    print("复验目录", output)
    print("每张掩码各验证 40 道，原来的 8 道已包含在内。", flush=True)
    summary = {}
    for name, label in LABELS.items():
        mask = np.ones(graph.edge_count, dtype=bool)
        mask[CLOSED_EDGES[name]] = False
        if mask.sum() != 2431 or graph.connected_count(np.flatnonzero(mask)) != 2431:
            raise ValueError(f"{label}的边数或连通性异常。")
        np.save(output / f"{name}.npy", mask, allow_pickle=False)
        report = evaluate(
            graph, tok, cases, mask, DECODE_CONFIG, label=label,
            draws=1, output=output / f"{name}.json",
        )
        metrics = report["metrics"]
        original_passes = sum(
            row["evaluation"]["accepted"]
            for row in report["records"] if row["id"] in original_ids
        )
        summary[name] = {
            "label": label, "previous_8_passes": ORIGINAL_PASSES[name],
            "rechecked_8_passes": original_passes,
            "other_32_passes": metrics["passed"] - original_passes,
            "metrics_40": metrics,
        }

    print("\n40 道验证题汇总")
    for name, row in summary.items():
        stats = row["metrics_40"]
        print(
            f"{row['label']} | 原 8 题复测 {row['rechecked_8_passes']}/8"
            f" | 另外 32 题 {row['other_32_passes']}/32"
            f" | 合计通过 {stats['passed']}/40 | 可解析 {stats['parsed']}/40"
        )
        if row["rechecked_8_passes"] != row["previous_8_passes"]:
            print(f"  原 8 题上次通过 {row['previous_8_passes']} 道，本次有差异，请留意复现波动。")

    first = summary["positive_1"]["metrics_40"]["passed"]
    second = summary["positive_2"]["metrics_40"]["passed"]
    selected = 2 if second > first else 1
    print(f"通过解组按 40 题通过数选择第 {selected} 轮，平局选较早轮次。")
    print("成对组只有第 2 轮可复验。")
    write_json(output / "summary.json", {
        "source_run": "formal-df45fea92ee6", "config": DECODE_CONFIG,
        "original_8_ids": sorted(original_ids), "results": summary,
        "selected_positive_epoch": selected,
    })
    archive = make_archive(str(output), "zip", root_dir=output.parent, base_dir=output.name)
    print("下载复验结果")
    display(FileLink(Path(archive).name))


# 按原 edge_index 顺序记录每张掩码关闭的 270 条边。
# positive_1 和 paired_2 来自 hard_mask.npy。positive_2 由最终 scores 经 PIDGraph.project 恢复。
CLOSED_EDGES = {
    "positive_1": [
        56, 60, 75, 80, 82, 116, 149, 160, 164, 168, 207, 229, 248, 262, 272,
        290, 299, 315, 359, 403, 404, 429, 453, 458, 469, 490, 502, 538, 585, 655,
        700, 731, 785, 812, 819, 821, 822, 824, 825, 826, 828, 834, 838, 862, 867,
        868, 882, 887, 892, 924, 937, 952, 954, 1044, 1061, 1078, 1081, 1086, 1087, 1090,
        1105, 1112, 1116, 1121, 1136, 1142, 1158, 1160, 1180, 1187, 1200, 1204, 1245, 1255, 1258,
        1265, 1271, 1280, 1287, 1288, 1293, 1299, 1304, 1315, 1323, 1369, 1376, 1377, 1379, 1389,
        1401, 1403, 1405, 1407, 1411, 1415, 1417, 1421, 1423, 1429, 1436, 1446, 1454, 1481, 1486,
        1488, 1490, 1492, 1494, 1496, 1504, 1506, 1524, 1547, 1549, 1550, 1552, 1553, 1558, 1565,
        1569, 1571, 1577, 1584, 1585, 1595, 1599, 1601, 1604, 1605, 1615, 1617, 1628, 1675, 1696,
        1729, 1731, 1739, 1745, 1775, 1783, 1785, 1799, 1801, 1807, 1814, 1824, 1826, 1845, 1850,
        1895, 1896, 1899, 1901, 1903, 1904, 1906, 1945, 1962, 1964, 1967, 1977, 1981, 1987, 1995,
        2004, 2008, 2010, 2028, 2031, 2052, 2056, 2064, 2074, 2090, 2093, 2095, 2096, 2104, 2118,
        2122, 2136, 2149, 2208, 2211, 2218, 2222, 2228, 2234, 2236, 2238, 2248, 2250, 2258, 2260,
        2278, 2284, 2286, 2287, 2288, 2314, 2315, 2321, 2328, 2329, 2342, 2349, 2353, 2357, 2361,
        2362, 2363, 2366, 2367, 2373, 2400, 2403, 2405, 2417, 2418, 2420, 2429, 2430, 2435, 2439,
        2457, 2459, 2469, 2482, 2485, 2486, 2488, 2490, 2491, 2492, 2498, 2500, 2504, 2505, 2506,
        2510, 2515, 2521, 2528, 2540, 2544, 2546, 2548, 2550, 2554, 2565, 2566, 2568, 2571, 2572,
        2574, 2585, 2586, 2587, 2589, 2591, 2593, 2594, 2599, 2628, 2644, 2656, 2660, 2662, 2679,
    ],
    "positive_2": [
        11, 56, 60, 75, 80, 82, 97, 116, 124, 149, 229, 299, 315, 346, 429,
        469, 545, 549, 585, 646, 690, 774, 818, 819, 821, 828, 834, 862, 868, 887,
        920, 924, 937, 949, 995, 1021, 1044, 1061, 1078, 1081, 1086, 1087, 1105, 1107, 1112,
        1116, 1127, 1144, 1158, 1160, 1180, 1187, 1200, 1204, 1219, 1223, 1258, 1271, 1280, 1293,
        1299, 1304, 1342, 1369, 1370, 1377, 1378, 1379, 1380, 1381, 1386, 1389, 1391, 1399, 1403,
        1405, 1407, 1411, 1413, 1415, 1417, 1421, 1423, 1429, 1436, 1446, 1450, 1454, 1475, 1481,
        1486, 1488, 1490, 1492, 1494, 1496, 1504, 1506, 1543, 1547, 1549, 1550, 1552, 1553, 1556,
        1558, 1565, 1569, 1577, 1599, 1601, 1604, 1615, 1617, 1630, 1675, 1701, 1729, 1731, 1733,
        1739, 1741, 1745, 1775, 1785, 1793, 1801, 1807, 1811, 1814, 1818, 1822, 1824, 1826, 1828,
        1833, 1835, 1845, 1847, 1850, 1851, 1880, 1895, 1896, 1899, 1901, 1903, 1904, 1906, 1907,
        1937, 1945, 1956, 1958, 1962, 1964, 1967, 1977, 1981, 1987, 1989, 1993, 1995, 1998, 2008,
        2028, 2031, 2056, 2064, 2072, 2074, 2076, 2090, 2092, 2093, 2095, 2096, 2122, 2149, 2163,
        2208, 2211, 2218, 2222, 2228, 2234, 2238, 2250, 2258, 2260, 2278, 2284, 2286, 2287, 2288,
        2290, 2315, 2324, 2328, 2336, 2340, 2342, 2349, 2357, 2361, 2362, 2363, 2366, 2367, 2372,
        2377, 2389, 2400, 2403, 2405, 2417, 2418, 2420, 2429, 2430, 2435, 2457, 2459, 2467, 2482,
        2484, 2485, 2486, 2488, 2490, 2492, 2498, 2500, 2502, 2505, 2506, 2510, 2528, 2540, 2544,
        2546, 2548, 2550, 2554, 2560, 2565, 2566, 2568, 2571, 2572, 2574, 2580, 2585, 2586, 2587,
        2589, 2591, 2594, 2595, 2615, 2628, 2631, 2636, 2644, 2646, 2650, 2656, 2660, 2679, 2684,
    ],
    "paired_2": [
        49, 50, 142, 144, 166, 187, 225, 226, 229, 259, 290, 297, 438, 454, 549,
        560, 570, 578, 591, 660, 687, 713, 741, 773, 788, 818, 821, 822, 824, 838,
        855, 868, 931, 945, 954, 970, 991, 994, 995, 1009, 1033, 1044, 1071, 1083, 1084,
        1086, 1087, 1089, 1090, 1092, 1105, 1110, 1112, 1160, 1176, 1182, 1204, 1205, 1213, 1219,
        1242, 1280, 1282, 1283, 1290, 1305, 1314, 1338, 1371, 1378, 1379, 1381, 1389, 1391, 1398,
        1400, 1403, 1405, 1407, 1409, 1411, 1415, 1417, 1421, 1423, 1429, 1442, 1446, 1475, 1486,
        1488, 1489, 1490, 1492, 1496, 1499, 1501, 1504, 1505, 1507, 1511, 1513, 1515, 1537, 1550,
        1553, 1554, 1558, 1565, 1566, 1577, 1585, 1599, 1601, 1605, 1613, 1615, 1617, 1633, 1656,
        1671, 1675, 1686, 1693, 1696, 1701, 1706, 1729, 1731, 1733, 1736, 1739, 1743, 1746, 1775,
        1785, 1811, 1812, 1814, 1818, 1822, 1824, 1826, 1828, 1837, 1840, 1845, 1847, 1850, 1880,
        1895, 1899, 1901, 1903, 1906, 1907, 1910, 1945, 1954, 1956, 1962, 1964, 1977, 1981, 1985,
        1995, 2004, 2012, 2018, 2028, 2031, 2041, 2064, 2072, 2074, 2076, 2078, 2082, 2090, 2096,
        2116, 2120, 2122, 2130, 2136, 2158, 2163, 2208, 2216, 2228, 2234, 2238, 2250, 2258, 2260,
        2278, 2284, 2287, 2288, 2328, 2336, 2340, 2342, 2357, 2359, 2361, 2362, 2363, 2365, 2366,
        2367, 2377, 2383, 2385, 2397, 2400, 2402, 2403, 2405, 2417, 2418, 2419, 2420, 2430, 2432,
        2435, 2436, 2453, 2459, 2469, 2484, 2488, 2490, 2491, 2492, 2500, 2505, 2506, 2519, 2521,
        2528, 2540, 2544, 2546, 2548, 2550, 2554, 2557, 2561, 2563, 2566, 2568, 2569, 2571, 2572,
        2574, 2580, 2585, 2587, 2589, 2591, 2593, 2624, 2628, 2646, 2647, 2656, 2679, 2688, 2690,
    ],
}

if __name__ == "__main__":
    if not all(key in globals() for key in ("backend", "tokenizer", "data_dir")):
        raise RuntimeError("请先运行 PID Notebook 到“加载模型和数据，并建立计算图”，再执行 %run -i pid_recheck40.py。")
    recheck_pid_masks(backend, tokenizer, data_dir)

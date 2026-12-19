#!/usr/bin/env python3
"""SFT 评测：盲测表 + 汇总统计。

1) 生成盲测打分表（隐藏模型名，每题 A/B/C 随机排列）：
    python scripts/score_sft.py --make-blind results/eval/sft-v3-160

   产物：
     scoring_blind.csv   待填的打分表（id / slot / output / 4 个维度分）
     blind_mapping.json  slot → 模型 的映射（评完再看，别提前打开）

2) 汇总统计（把分填到 scoring_blind.csv 的 4 个维度列后）：
    python scripts/score_sft.py --analyze results/eval/sft-v3-160

   可选指定对比方向（不指定则自动枚举所有模型两两对比）：
    python scripts/score_sft.py --analyze results/eval/sft-v3-160 \
        --pair "16L-SFT-v3,6L-SFT-v1" --pair "16L-SFT-v3,16L-base"

   产物：
     final_report.md     自动指标之外的 AI/人工盲评分 + 分类总分 + A/B 胜率（bootstrap 95% CI）

评分列：rel（相关性）、flu（流畅度）、corr（正确性）、fmt（格式），1~5 分。
A/B 胜率按每题 4 维总分比较：胜=1、平=0.5、负=0，95% CI 用 bootstrap。
注意：若评分由 AI 评判员完成，报告里应明确写“AI 初评”，不能当作人工复评。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics as stat
import sys
from collections import defaultdict

DIMS = ["rel", "flu", "corr", "fmt"]


def make_blind(out_dir: str, seed: int = 20261214):
    rows = list(csv.DictReader(open(os.path.join(out_dir, "outputs.csv"), encoding="utf-8")))
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    rng = random.Random(seed)
    blind, mapping = [], {}
    for pid in sorted(by_id):
        items = by_id[pid]
        slots = [chr(ord("A") + i) for i in range(len(items))]
        rng.shuffle(slots)
        mapping[pid] = {}
        for slot, r in zip(slots, items):
            mapping[pid][slot] = r["model"]
            blind.append({"id": pid, "category": r["category"], "prompt": r["prompt"],
                          "slot": slot,
                          "model": "",  # 留空，评完由 mapping 还原
                          "output": r["output"],
                          "rel": "", "flu": "", "corr": "", "fmt": ""})
    random.Random(seed + 1).shuffle(blind)
    with open(os.path.join(out_dir, "scoring_blind.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blind[0].keys()))
        w.writeheader()
        w.writerows(blind)
    json.dump(mapping, open(os.path.join(out_dir, "blind_mapping.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"盲测表: {os.path.join(out_dir, 'scoring_blind.csv')}（{len(blind)} 行）")
    print(f"映射  : {os.path.join(out_dir, 'blind_mapping.json')}（评完再看）")


def bootstrap_win_rate(per, seed: int = 0, n_boot: int = 10000):
    rng = random.Random(seed)
    boots = sorted(stat.mean(rng.choices(per, k=len(per))) for _ in range(n_boot))
    return boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def pair_stats(rows, left: str, right: str, seed: int = 0):
    """按题比较两个模型的总分；返回 (胜/平/负, 胜率, CI 下界, CI 上界, n)。"""
    wins = ties = losses = 0
    per = []
    for pid in sorted({r["id"] for r in rows}):
        rs = {r["model"]: r for r in rows if r["id"] == pid}
        if left not in rs or right not in rs:
            continue
        a, b = rs[left]["total"], rs[right]["total"]
        if a > b:
            wins += 1
            per.append(1.0)
        elif a == b:
            ties += 1
            per.append(0.5)
        else:
            losses += 1
            per.append(0.0)
    if not per:
        return None
    lo, hi = bootstrap_win_rate(per, seed=seed)
    return wins, ties, losses, stat.mean(per), lo, hi, len(per)


def analyze(out_dir: str, blind_name: str = "scoring_blind.csv",
            pairs: list[str] | None = None, seed: int = 0):
    blind = list(csv.DictReader(open(os.path.join(out_dir, blind_name), encoding="utf-8")))
    mapping = json.load(open(os.path.join(out_dir, "blind_mapping.json"), encoding="utf-8"))

    # 还原模型
    rows = []
    for r in blind:
        if not r["rel"]:
            continue
        model = mapping[r["id"]][r["slot"]]
        sc = {d: float(r[d]) for d in DIMS}
        rows.append({**r, "model": model, **sc, "total": sum(sc.values())})
    if not rows:
        print("scoring_blind.csv 还没填分（rel/flu/corr/fmt 都是空的）")
        return
    print(f"已打分 {len(rows)} / {len(blind)} 行")

    models = sorted({r["model"] for r in rows})
    cats = sorted({r["category"] for r in rows})
    print("\n=== 各模型均分（1~5）===")
    print(f"{'模型':<16}{'n':>4}{'相关性':>7}{'流畅度':>7}{'正确性':>7}{'格式':>7}{'总分':>7}")
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        print(f"{m:<16}{len(rs):>4}" + "".join(f"{stat.mean([r[d] for r in rs]):>8.2f}" for d in DIMS)
              + f"{stat.mean([r['total'] for r in rs]):>8.2f}")

    print("\n=== 分类均分（总分）===")
    print(f"{'类别':<8}" + "".join(f"{m:>16}" for m in models))
    for c in cats:
        cells = []
        for m in models:
            rs = [r for r in rows if r["model"] == m and r["category"] == c]
            cells.append(f"{stat.mean([r['total'] for r in rs]):>16.2f}" if rs else f"{'-':>16}")
        print(f"{c:<8}" + "".join(cells))

    # 指定对比优先；否则自动枚举所有两两对比
    if pairs:
        pair_list = []
        for spec in pairs:
            left, sep, right = spec.partition(",")
            if not sep or not left or not right:
                raise SystemExit(f"--pair 需要 'A,B' 格式，收到：{spec!r}")
            pair_list.append((left.strip(), right.strip()))
    else:
        pair_list = [(models[i], models[j])
                     for i in range(len(models)) for j in range(i + 1, len(models))]

    results = []
    print("\n=== 配对 A/B 胜率（按每题 4 维总分）===")
    for left, right in pair_list:
        st = pair_stats(rows, left, right, seed=seed)
        if st is None:
            print(f"{left} vs {right}: 数据不完整，跳过")
            continue
        wins, ties, losses, win, lo, hi, n = st
        results.append((left, right, wins, ties, losses, win, lo, hi, n))
        print(f"{left} vs {right}: {win * 100:.1f}% (95% CI {lo * 100:.1f}% ~ {hi * 100:.1f}%), "
              f"n={n}，胜/平/负={wins}/{ties}/{losses}")

    # 写 final_report.md
    out = ["# SFT 评测最终报告", "", "## 盲评分均分（1~5）", "",
           "| 模型 | n | 相关性 | 流畅度 | 正确性 | 格式 | 总分（/20） |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        out.append(f"| {m} | {len(rs)} | " + " | ".join(
            f"{stat.mean([r[d] for r in rs]):.2f}" for d in DIMS) + f" | {stat.mean([r['total'] for r in rs]):.2f} |")
    out += ["", "> 若评分列由 AI 评判员按评分卡盲评填写，以上为 **AI 初评**，不是人工复评。", "",
            "## 分类总分", "", "| 类别 | " + " | ".join(models) + " |",
            "|---|" + "---|" * len(models)]
    for c in cats:
        cells = []
        for m in models:
            rs = [r for r in rows if r["model"] == m and r["category"] == c]
            cells.append(f"{stat.mean([r['total'] for r in rs]):.2f}" if rs else "-")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    if results:
        out += ["", "## 配对 A/B 胜率（按每题 4 维总分，平局 0.5）", "",
                "| 对比 | 胜率 | 95% CI | 胜/平/负 | n |",
                "|---|---:|---|---:|---:|"]
        for left, right, wins, ties, losses, win, lo, hi, n in results:
            out.append(f"| {left} vs {right} | {win * 100:.1f}% | "
                       f"{lo * 100:.1f}% ~ {hi * 100:.1f}% | {wins}/{ties}/{losses} | {n} |")
    path = os.path.join(out_dir, "final_report.md")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"\n已写: {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-blind", metavar="DIR")
    ap.add_argument("--analyze", metavar="DIR")
    ap.add_argument("--pair", action="append", default=[],
                    help="对比方向 'A,B'，可重复；不指定则自动枚举所有两两对比")
    ap.add_argument("--seed", type=int, default=20261214, help="--make-blind 的随机种子")
    ap.add_argument("--boot-seed", type=int, default=0, help="A/B bootstrap 的随机种子（默认 0，可复现历史报告）")
    args = ap.parse_args()
    if args.make_blind:
        make_blind(args.make_blind, args.seed)
    if args.analyze:
        analyze(args.analyze, pairs=args.pair or None, seed=args.boot_seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

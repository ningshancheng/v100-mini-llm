#!/usr/bin/env python3
"""把 6L（305k 全量）、12L（2h pilot）和 16L（305k 全量）放在同一张图里比较。

用法（仓库根目录）：
    python scripts/compare_pretrain_runs.py \
        --out-png results/figures/pretrain_6l_12l_16l_full.png \
        --out-md results/reports/pretrain_16l_full_report.md

默认读取仓库内 results/logs/ 的 6L / 12L / 16L 训练日志（原始日志见 results/README.md）。
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from datetime import datetime

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_ROOT, ".mplcache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOKENS_PER_STEP = 24576
RE_STEP = re.compile(
    r"^step\s+(\d+)/(\d+)\s*\|\s*loss\s+([\d.]+)\s*\|\s*lr\s+([\d.eE+-]+)"
    r"\s*\|\s*([\d,]+)\s*tok/s\s*\|\s*([\d.]+)\s*ms/step"
)
RE_EVAL = re.compile(r"^\s*\[eval\]\s+step\s+(\d+)\s+val_loss\s+([\d.]+)")
RE_HDR = re.compile(r"^=== (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) .*out=(\S+)")
RE_EXIT = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) 训练退出")


def parse_log(path: str):
    evals: dict[int, float] = {}
    steps, tps, ms = [], [], []
    start = end = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RE_EVAL.match(line)
            if m:
                evals[int(m.group(1))] = float(m.group(2))
                continue
            m = RE_STEP.match(line)
            if m:
                steps.append(int(m.group(1)))
                tps.append(int(m.group(5).replace(",", "")))
                ms.append(float(m.group(6)))
                continue
            m = RE_HDR.match(line)
            if m and start is None:
                start = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ")
            m = RE_EXIT.match(line)
            if m:
                end = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ")
    wall_h = (end - start).total_seconds() / 3600 if (start and end) else None
    return {
        "evals": evals,
        "last_step": max(steps) if steps else 0,
        "tps": float(np.mean(tps)) if tps else 0.0,
        "ms": float(np.mean(ms)) if ms else 0.0,
        "wall_h": wall_h,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log6", default="results/logs/pretrain_6l.log")
    ap.add_argument("--log12", default="results/logs/pretrain_12l.log")
    ap.add_argument("--log16", default="results/logs/pretrain_16l.log")
    ap.add_argument("--out-png", default="results/figures/pretrain_6l_12l_16l_full.png")
    ap.add_argument("--out-md", default="results/reports/pretrain_16l_full_report.md")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    os.chdir(_ROOT)

    r6 = parse_log(args.log6)
    r12 = parse_log(args.log12)
    r16 = parse_log(args.log16)
    if not r16["evals"]:
        raise SystemExit("16L 日志里还没有 [eval] 记录")

    e6, e12, e16 = r6["evals"], r12["evals"], r16["evals"]
    last16 = max(e16)
    milestones = [2000, 4000, 6000, 8000, 10000, 14000, 18000, 24000, 30000, 36000,
                  40000, 60000, 80000, 100000, 120000, 140000, 160000, 180000, 200000,
                  220000, 240000, 260000, 280000, 300000, 304000]
    steps = [s for s in milestones if s in e6 and s in e16]

    lines = []
    lines.append("# 16L 305k 全量 vs 6L / 12L\n")
    lines.append("- 6L：`results/logs/pretrain_6l.log`，305k 步 / 7.50B token，275.9M 参数，bs12×accum2")
    lines.append("- 12L：`results/logs/pretrain_12l.log`，10,000 步 / 245.8M token，318.4M 参数，bs8×accum3")
    lines.append("- 16L：`results/logs/pretrain_16l.log`，305k 步 / 7.496B token，346.7M 参数，bs8×accum3（8h 试点 37k + 续训 268k）")
    lines.append("- 三者：block 512、Qwen 151,665 词表、fp16、lr 6e-4 + warmup 2000、同数据流/seed。6L 首次启动按 302.5k cosine，step 172k 后重启才延长到 305k（日志有“余弦曲线会被拉伸”警告），因此 6L 与 12L/16L 的 schedule 不完全严格一致。")
    lines.append("")
    lines.append(f"## 同步数 val_loss（16L 最后 eval step {last16:,}）\n")
    lines.append("| step | 已见 token | 6L | 12L | 16L | 16L−6L | 16L−12L |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for s in steps:
        v6, v16 = e6[s], e16[s]
        v12 = e12.get(s)
        d6 = v16 - v6
        d12 = f"{v16 - v12:+.4f}" if v12 is not None else "—"
        v12s = f"{v12:.4f}" if v12 is not None else "—"
        lines.append(f"| {s:,} | {s*TOKENS_PER_STEP/1e6:.1f}M | {v6:.4f} | {v12s} | {v16:.4f} | {d6:+.4f} | {d12} |")
    lines.append("")
    lines.append("## 吞吐 / 时间 / 最终评测\n")
    lines.append("- 16L：305,000 步 / 7,495,680,000 token；8h 试点 37,000 步（纯训练 473.8 分钟）+ 续训 268,000 步（纯训练 3,585.1 分钟）= **纯训练 67.65h**；从首次启动到结束墙钟 **72h14m**（非训练约 4.6h：断点间隔 2.14h + eval/存盘约 2.46h）。")
    lines.append("- 16L：全程平均约 30.8k tok/s（8h 试点 32.0k；续训 30.6k），峰值显存 14.46 GiB/卡，Xid 0。")
    lines.append("- 16L 功耗：270W → 240W → 210W（训练中按操作者要求两次下调）；210W 下约 30.5k tok/s。")
    lines.append(f"- 16L 最后训练 eval：step {last16:,}，val_loss {e16[last16]:.4f}；6L 同 step 为 {e6[last16]:.4f}（差 {e16[last16]-e6[last16]:+.4f}）")
    lines.append("- 独立复评（960 个 512-token 窗口 / 491,520 token；`--batch-size 4 --val-batches 240`）：16L **3.0873** / ppl **21.92**；6L 最终 **3.3021** / ppl **27.17**；16L 低 0.2148，ppl 低约 19.3%。")
    lines.append("- 最终 checkpoint：`checkpoints_pretrain_16l/ckpt_step305000.pt`；独立复评日志：`results/logs/pretrain_16l_final_eval.log`。")
    if 10000 in e16 and 10000 in e12:
        lines.append(f"- 10,000 步三模型对比：6L {e6[10000]:.4f} / 12L {e12[10000]:.4f} / 16L {e16[10000]:.4f}")
    lines.append("")
    lines.append("## 解释与限制\n")
    lines.append("- 16L 已跑完全量 305k；最终独立 val_loss 3.0873，比 6L 最终独立 val_loss 3.3021 低 0.2148（ppl 21.92 vs 27.17，约低 19.3%）。")
    lines.append("- 同 step 16L 几乎全程领先 6L（仅 2k 时高 0.004），差距从 10k 的 -0.124 扩大到 304k 的 -0.216；16L 在 192k 步（训练 eval 3.3002）首次低于 6L 最终 3.3044。")
    lines.append("- 12L 只跑到 10k 步，所以 10k 之后无 12L 数据；16L 在 10k 之后主要和 6L 的长曲线对比。")
    lines.append("- 本报告只比较预训练（截至 2026-12-17）；16L 的 SFT v3（2026-12-18）见 `docs/sft.md`。预训练生成样例仍有复读、主题漂移和指令能力不足。")
    lines.append("- 16L 比 6L 多 70.8M 参数（+25.7%），峰值显存 14.46 GiB/卡；当前 210W 限功耗下约 30.5k tok/s。")
    lines.append("- 6L 全量期间发生 3 次 SIGTERM 重启（原因未记录，仓库内无 Xid 证据）；墙钟约 48h12m。")
    lines.append("")
    md = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)) or ".", exist_ok=True)
    open(args.out_md, "w", encoding="utf-8").write(md + "\n")
    print(md)

    if not args.no_plot:
        ex6 = np.array(sorted(e6))
        ev6 = np.array([e6[s] for s in ex6])
        ex12 = np.array(sorted(e12))
        ev12 = np.array([e12[s] for s in ex12])
        ex16 = np.array(sorted(e16))
        ev16 = np.array([e16[s] for s in ex16])
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
        ax = axes[0]
        m6 = ex6 <= last16
        ax.plot(ex6[m6], ev6[m6], "o-", color="#1f77b4", ms=3.5, lw=1.2, label="6L 275.9M")
        ax.plot(ex12, ev12, "s-", color="#ff7f0e", ms=4.5, lw=1.5, label="12L pilot (10k steps)")
        ax.plot(ex16, ev16, "^-", color="#2ca02c", ms=4.5, lw=1.6, label="16L 346.7M (305k)")
        ax.set_xlabel("step (24,576 tokens/step)")
        ax.set_ylabel("val_loss")
        ax.set_title(f"Val loss — 6L vs 12L vs 16L (to step {last16:,})")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="upper right", fontsize=8)
        ax.tick_params(labelsize=8)

        ax = axes[1]
        zoom = 12000
        m6 = ex6 <= zoom
        m12 = ex12 <= zoom
        m16 = ex16 <= zoom
        ax.plot(ex6[m6], ev6[m6], "o-", color="#1f77b4", ms=4, lw=1.3, label="6L")
        ax.plot(ex12[m12], ev12[m12], "s-", color="#ff7f0e", ms=5, lw=1.5, label="12L pilot")
        ax.plot(ex16[m16], ev16[m16], "^-", color="#2ca02c", ms=5, lw=1.5, label="16L")
        ax.set_xlabel("step")
        ax.set_ylabel("val_loss")
        ax.set_title("Zoom: first 12k steps")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="upper right", fontsize=8)
        ax.tick_params(labelsize=8)
        fig.suptitle("V100 Mini-LLM | 6L/12L/16L | 2x V100 | fp16 | block 512 | lr 6e-4 cosine", fontsize=11)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_png)) or ".", exist_ok=True)
        fig.savefig(args.out_png, dpi=130, bbox_inches="tight", facecolor="white")
        print(f"plot -> {args.out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

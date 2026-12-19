#!/usr/bin/env python3
"""对比 6 层 305k 基座与 12 层 pilot 在相同步数/相同墙钟下的验证损失。

用法（在仓库根目录）：
    python scripts/compare_12l_pilot.py \
        --log12 results/logs/pretrain_12l.log \
        --out-png results/figures/pretrain_12l_vs_6l.png \
        --out-md results/reports/pretrain_12l_pilot_report.md

默认读取仓库内 results/logs/ 的 6L / 12L 训练日志与 GPU 采样 CSV。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from datetime import datetime, timedelta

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
RE_PILOT_START = re.compile(r"^=== (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) 12L pilot")


def ema(x: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    out = np.empty_like(x)
    acc = float(x[0])
    for i, v in enumerate(x):
        acc = alpha * acc + (1 - alpha) * float(v)
        out[i] = acc
    return out


def parse_log(path: str):
    steps, losses, tps, ms = [], [], [], []
    evals: dict[int, float] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RE_STEP.match(line)
            if m:
                steps.append(int(m.group(1)))
                losses.append(float(m.group(3)))
                tps.append(int(m.group(5).replace(",", "")))
                ms.append(float(m.group(6)))
                continue
            m = RE_EVAL.match(line)
            if m:
                evals[int(m.group(1))] = float(m.group(2))
    last = {}
    for s, l, t, msv in zip(steps, losses, tps, ms):
        last[s] = (l, t, msv)
    xs = np.array(sorted(last))
    tr = np.array([last[s][0] for s in xs])
    tp = np.array([last[s][1] for s in xs])
    tm = np.array([last[s][2] for s in xs])
    ex = np.array(sorted(evals))
    ev = np.array([evals[s] for s in ex])
    return xs, tr, tp, tm, ex, ev


def interp(ev: dict[int, float], step: float) -> float | None:
    if not ev:
        return None
    ks = sorted(ev)
    if step <= ks[0]:
        return ev[ks[0]]
    if step >= ks[-1]:
        return ev[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= step <= b:
            t = (step - a) / (b - a)
            return ev[a] + t * (ev[b] - ev[a])
    return None


def read_12l_wall_hours(log_path: str):
    """从 12L 日志头和「训练退出」行读实际墙钟小时数。"""
    start = end = None
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RE_PILOT_START.match(line)
            if m and start is None:
                start = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ")
            m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) 训练退出", line)
            if m:
                end = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ")
    if start and end:
        return (end - start).total_seconds() / 3600.0
    return None


def read_six_wall_clock(csv_path: str, start: datetime, hours: float):
    """6L 首次运行（无重启段）在 start+hours 墙钟对应的 step。"""
    rows: dict[int, datetime] = {}
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        try:
            s = int(r["step"])
            if s > 170000:
                continue
            ts = datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
        except Exception:
            continue
        rows.setdefault(s, ts)
    target = start + timedelta(hours=hours)
    below = max(((s, t) for s, t in rows.items() if t <= target), default=None)
    above = min(((s, t) for s, t in rows.items() if t >= target), default=None)
    if below is None or above is None:
        return None
    s0, t0 = below
    s1, t1 = above
    if t1 == t0:
        return float(s0)
    return s0 + (s1 - s0) * (target - t0).total_seconds() / (t1 - t0).total_seconds()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log6", default="results/logs/pretrain_6l.log")
    ap.add_argument("--log12", default="results/logs/pretrain_12l.log")
    ap.add_argument("--gpu6", default="results/logs/gpu_6l.csv")
    ap.add_argument("--six-start", default="2026-12-10 08:32:30")
    ap.add_argument("--budget-hours", type=float, default=2.0)
    ap.add_argument("--out-png", default="results/figures/pretrain_12l_vs_6l.png")
    ap.add_argument("--out-md", default="results/reports/pretrain_12l_pilot_report.md")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    os.chdir(_ROOT)

    xs6, tr6, tp6, tm6, ex6, ev6 = parse_log(args.log6)
    xs12, tr12, tp12, tm12, ex12, ev12 = parse_log(args.log12)
    if len(xs12) == 0:
        raise SystemExit("12L 日志里还没有 step 记录")

    ev6d = {int(s): float(v) for s, v in zip(ex6, ev6)}
    ev12d = {int(s): float(v) for s, v in zip(ex12, ev12)}

    last_step = int(xs12[-1])
    stop_step = int(ex12[-1]) if len(ex12) else last_step
    six_tokens = last_step * TOKENS_PER_STEP

    six_start = datetime.strptime(args.six_start, "%Y-%m-%d %H:%M:%S")
    six_step_at_budget = read_six_wall_clock(args.gpu6, six_start, args.budget_hours)
    six_val_at_budget = interp(ev6d, six_step_at_budget) if six_step_at_budget else None
    six_val_at_same_tokens = interp(ev6d, last_step)

    wall_hours12 = read_12l_wall_hours(args.log12)
    six_step_at_wall = read_six_wall_clock(args.gpu6, six_start, wall_hours12) if wall_hours12 else None
    six_val_at_wall = interp(ev6d, six_step_at_wall) if six_step_at_wall else None

    tps12_avg = float(np.mean(tp12)) if len(tp12) else 0.0
    ms12_avg = float(np.mean(tm12)) if len(tm12) else 0.0
    # 12L 达到 stop_step 的纯训练时间；墙钟另加启动/评测/存盘
    pure_min12 = last_step * ms12_avg / 1000 / 60

    lines = []
    lines.append("# 12 层预训练 2 小时试点 vs 6 层 305k 基座\n")
    lines.append(f"- 12L 配置：12 层 / 768 维 / 12 头，318.4M 参数，每步 {TOKENS_PER_STEP:,} token")
    lines.append("- 6L 对照：`results/logs/pretrain_6l.log`，305k 步 / 7.5B token，275.9M 参数，每步 24,576 token（172k 后由 302.5k cosine 延长到 305k）")
    lines.append("- 配方对齐：同数据流、同 seed、同 lr 6e-4 + warmup 2000 + 305k cosine、同 fp16；6L 前 172k 的 schedule 与 12L 不完全严格一致；"
                 "12L loss_chunk=1024（只影响显存/速度，不影响 loss 数学）")
    lines.append("")
    lines.append("## 同 token（同步数）对比：val_loss\n")
    lines.append("| step | 已见 token | 6L val_loss | 12L val_loss | 差值(12L-6L) |")
    lines.append("|---|---|---|---|---|")
    for s in sorted(ev12d):
        if s in ev6d:
            d = ev12d[s] - ev6d[s]
            lines.append(f"| {s:,} | {s*TOKENS_PER_STEP/1e6:.1f}M | {ev6d[s]:.4f} | {ev12d[s]:.4f} | {d:+.4f} |")
    lines.append("")
    lines.append("## 同墙钟（~{}h）对比\n".format(args.budget_hours))
    if six_step_at_budget:
        lines.append(f"- 6L 首次运行在 {args.budget_hours:g} 小时墙钟时约到 step **{six_step_at_budget:,.0f}**，"
                     f"val_loss 约 **{six_val_at_budget:.4f}**（相邻 eval 线性插值）")
    lines.append(f"- 12L 跑到 step **{last_step:,}**（最后 eval step {stop_step:,}），"
                 f"val_loss **{ev12d.get(stop_step, float('nan')):.4f}**；"
                 + (f"实际墙钟 **{wall_hours12*60:.1f} 分钟**（含评测/存盘，纯训练约 {pure_min12:.1f} 分钟）" if wall_hours12 else ""))
    if six_step_at_wall:
        lines.append(f"- 按 12L 的实际墙钟（{wall_hours12*60:.1f} 分钟）对齐：6L 约到 step **{six_step_at_wall:,.0f}**，"
                     f"val_loss 约 **{six_val_at_wall:.4f}**")
    lines.append(f"- 同 token 对照：6L 在 step {last_step:,} 的 val_loss 约 "
                 f"**{six_val_at_same_tokens:.4f}**" if six_val_at_same_tokens is not None else "")
    lines.append("")
    lines.append("## 吞吐 / 时间\n")
    lines.append(f"- 12L：平均 {tps12_avg:,.0f} tok/s，{ms12_avg:.0f} ms/step；"
                 f"纯训练约 {pure_min12:.1f} 分钟")
    lines.append(f"- 达到 10,000 步（{last_step*TOKENS_PER_STEP/1e6:.1f}M token）"
                 f"约为 6L 全量 305k 步的 {last_step/305000*100:.1f}%")
    lines.append("")
    lines.append("## 解释与限制\n")
    lines.append("- 12L 的 2 小时只是全量预训练的约 3%，绝对质量远低于 6L 305k 最终模型；")
    lines.append("- 同 step/token 对比用于看『多一层容量在学习曲线上是否更快』；同墙钟对比用于回答"
                 "『2 小时内谁更强』——12L 每 token 计算量约多 27%，同样的 2 小时看到的 token 更少。")
    lines.append("")
    md = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)) or ".", exist_ok=True)
    open(args.out_md, "w", encoding="utf-8").write(md + "\n")
    print(md)

    if not args.no_plot:
        n6 = int(np.searchsorted(xs6, 14000))
        m12 = xs12 <= 14000
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
        ax = axes[0]
        ax.plot(ex6[ex6 <= 14000], ev6[ex6 <= 14000], "o-", color="#1f77b4", ms=4, lw=1.4, label="6L val_loss")
        ax.plot(ex12, ev12, "s-", color="#d62728", ms=5, lw=1.6, label="12L val_loss (pilot)")
        ylo = min(float(ev6[ex6 <= 14000].min()), float(ev12.min())) - 0.22
        yhi = max(float(ev6[ex6 <= 14000].max()), float(ev12.max())) + 0.06
        ax.set_ylim(ylo, yhi)
        if six_step_at_budget:
            ax.axvline(six_step_at_budget, color="#1f77b4", ls=":", lw=1.2)
            ax.plot([six_step_at_budget], [six_val_at_budget], "o", color="#1f77b4", ms=7, mfc="none")
            ax.annotate(f"6L @ {args.budget_hours:g}h\nstep {six_step_at_budget:,.0f}\nval {six_val_at_budget:.3f}",
                        xy=(six_step_at_budget, six_val_at_budget), xytext=(0, 18),
                        textcoords="offset points", fontsize=8, color="#1f77b4", ha="center")
        ax.axvline(last_step, color="#d62728", ls=":", lw=1.2)
        ax.plot([last_step], [ev12[-1]], "s", color="#d62728", ms=7, mfc="none")
        ax.annotate(f"12L @ {last_step:,} steps\nval {ev12[-1]:.3f}",
                    xy=(last_step, ev12[-1]), xytext=(0, -30), textcoords="offset points",
                    fontsize=8, color="#d62728", ha="center")
        ax.set_xlabel("step (both models: 24,576 tokens/step)")
        ax.set_ylabel("val_loss")
        ax.set_title("Val loss — 6L 276M vs 12L 318M (same recipe)")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="upper right", fontsize=8)
        ax.tick_params(labelsize=8)

        ax = axes[1]
        ax.plot(xs6[:n6], ema(tr6[:n6]), color="#1f77b4", lw=1.3, label="6L train loss EMA(0.9)")
        ax.plot(xs12[m12], ema(tr12[m12]), color="#d62728", lw=1.3, label="12L train loss EMA(0.9)")
        ax.set_xlabel("step")
        ax.set_ylabel("train loss")
        ax.set_title("Train loss (EMA) — first 14k steps")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="upper right", fontsize=8)
        ax.tick_params(labelsize=8)
        fig.suptitle("V100 Mini-LLM | 6L vs 12L pilot | 2x V100 | fp16 | block 512 | lr 6e-4 cosine",
                     fontsize=11)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_png)) or ".", exist_ok=True)
        fig.savefig(args.out_png, dpi=130, bbox_inches="tight", facecolor="white")
        print(f"plot -> {args.out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

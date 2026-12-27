#!/usr/bin/env python3
"""全量预训练最终 loss 曲线（按 step 画，避开多次重启导致的 step→时间映射问题）。

用法（仓库根目录）：
    python scripts/plot_pretrain_curve.py
    python scripts/plot_pretrain_curve.py --log results/logs/pretrain_6l.log \
        --out results/figures/pretrain_6l_full.png
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_ROOT, ".mplcache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RE_STEP = re.compile(
    r"^step\s+(\d+)/(\d+)\s*\|\s*loss\s+([\d.]+)\s*\|\s*lr\s+([\d.eE+-]+)"
    r"\s*\|\s*([\d,]+)\s*tok/s\s*\|\s*([\d.]+)\s*ms/step"
)
RE_EVAL = re.compile(r"^\s*\[eval\]\s+step\s+(\d+)\s+val_loss\s+([\d.]+)")
RE_START = re.compile(r"^启动：")


def ema(x: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * acc + (1 - alpha) * v
        out[i] = acc
    return out


def parse_log(path: str):
    steps, losses, lrs = [], [], []
    evals: dict[int, float] = {}
    restarts: list[int] = []
    run_start = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if RE_START.match(line):
                if run_start is not None and run_start > 100:
                    restarts.append(run_start)
                run_start = None
                continue
            m = RE_STEP.match(line)
            if m:
                s = int(m.group(1))
                if run_start is None:
                    run_start = s
                steps.append(s)
                losses.append(float(m.group(3)))
                lrs.append(float(m.group(4)))
                continue
            m = RE_EVAL.match(line)
            if m:
                evals[int(m.group(1))] = float(m.group(2))
    if run_start is not None and run_start > 100:
        restarts.append(run_start)
    restarts = sorted(set(restarts))
    # 同一 step 可能被多次 run 记录（断点续训会重跑），保留最后一次
    last = {}
    for s, l, lr in zip(steps, losses, lrs):
        last[s] = (l, lr)
    xs = np.array(sorted(last))
    ls = np.array([last[s][0] for s in xs])
    lrs = np.array([last[s][1] for s in xs])
    ex = np.array(sorted(evals))
    ev = np.array([evals[s] for s in ex])
    return xs, ls, lrs, ex, ev, restarts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="results/logs/pretrain_6l.log")
    ap.add_argument("--zoom", type=int, default=60000)
    ap.add_argument("--out", default="results/figures/pretrain_6l_full.png")
    ap.add_argument("--title", default="",
                    help="第一幅图标题；默认是 6L 全量配方标题")
    ap.add_argument("--suptitle", default="",
                    help="总标题；默认是 6L 全量配方标题")
    ap.add_argument("--ylim", default="",
                    help="第一幅图 y 轴范围，如 3.0,10.3；默认 3.15,5.7（6L 配方）")
    args = ap.parse_args()

    xs, ls, lrs, ex, ev, restarts = parse_log(args.log)
    sm = ema(ls, 0.9)
    final_val = ev[-1]
    print(f"step 范围 : {xs[0]:,} -> {xs[-1]:,}（{len(xs):,} 个记录点）")
    print(f"重启点    : {restarts}")
    print(f"train loss: 最近 5k 步均值 {ls[-50:].mean():.4f}（EMA {sm[-1]:.4f}）")
    print(f"val loss  : 最终 {final_val:.4f} / ppl {math.exp(final_val):.2f} / "
          f"{final_val / math.log(2):.3f} bits/token")
    print(f"val 最优  : {ev.min():.4f} @ step {ex[ev.argmin()]:,}")

    fig, axes = plt.subplots(2, 1, figsize=(15, 9.5), constrained_layout=True)
    i0 = int(np.searchsorted(xs, xs[-1] - args.zoom))
    lo = min(ls[i0:].min(), ev[ex >= xs[i0]].min() if (ex >= xs[i0]).any() else ls[i0:].min())
    hi = max(ls[i0:].max(), ev[ex >= xs[i0]].max() if (ex >= xs[i0]).any() else ls[i0:].max())

    def draw(ax, x0, ylim, title):
        ax.set_xlim(x0, xs[-1])
        ax.set_ylim(*ylim)
        ax.plot(xs, ls, color="#9ecae1", lw=0.6, alpha=0.6, label="train loss (per 100 steps)")
        ax.plot(xs, sm, color="#1f77b4", lw=1.6, label="train loss EMA(alpha=0.9)")
        ax.plot(ex, ev, "o-", color="#d62728", ms=3.5, lw=1.1, label="val loss")
        for i, r in enumerate(restarts):
            if x0 <= r <= xs[-1]:
                ax.axvline(r, color="#999999", ls=":", lw=1.2,
                           label="restart" if i == 0 else None)
        ax.grid(alpha=0.25, ls="--")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title(title, fontsize=11, loc="left")
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
        ax.set_xlabel("step", fontsize=9)
        ax.tick_params(labelsize=8)

    ylim0 = tuple(float(v) for v in args.ylim.split(",")) if args.ylim else (3.15, 5.7)
    title0 = args.title or (
        f"V100 Mini-LLM | 6L/768d 276M GPT | 305k steps / 7.5B tokens | last train eval "
        f"{final_val:.4f} (ppl {math.exp(final_val):.1f})")
    draw(axes[0], xs[0], ylim0, title0)
    draw(axes[1], xs[i0], (lo - 0.02, hi + 0.02),
         f"last {args.zoom / 1000:.0f}k steps zoom ({xs[i0]:,} -> {xs[-1]:,})")

    suptitle = args.suptitle or (
        "GPT pretrain | 2x Tesla V100 16GB | fp16 | global bs 24 | block 512 | lr 6e-4 cosine")
    fig.suptitle(suptitle, fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"已保存    : {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

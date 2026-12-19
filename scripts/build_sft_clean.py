#!/usr/bin/env python3
"""从现有 SFT 缓存构建"清洗版"：去掉被截断（吃不到 <|im_end|>）和高复读的样本，
保留原始验证集不变（保证 v1/v2 val_loss 可比）。

用法：
    python scripts/build_sft_clean.py \
        --src cache/sft_200k --dst cache/sft_clean \
        --max-rep 0.30 --eos-id 151645

--val-count 默认 0：优先用源 meta 的 n_val；没有则按训练脚本同样的
max(50, int(samples * val_ratio)) 推导（v1/v2 的 sft_200k 即 3999）。
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def rep4_tokens(x: np.ndarray) -> float:
    x = x[x != -100]
    if len(x) < 8:
        return 0.0
    grams = [tuple(x[i:i + 4]) for i in range(len(x) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="cache/sft_200k")
    ap.add_argument("--dst", default="cache/sft_clean")
    ap.add_argument("--val-count", type=int, default=0,
                    help="验证集条数；0=自动（优先源 meta.n_val，否则按 val_ratio 推导）")
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--max-rep", type=float, default=0.30)
    ap.add_argument("--eos-id", type=int, default=151645, help="<|im_end|> 的 token id")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.dst + ".meta.json") and not args.force:
        print(f"已存在 {args.dst}.*，跳过（--force 强制重建）")
        return 0

    t0 = time.time()
    off = np.fromfile(args.src + ".offsets.i64", dtype=np.int64)
    ids = np.memmap(args.src + ".ids.i32", dtype=np.int32, mode="r")
    lab = np.memmap(args.src + ".labels.i32", dtype=np.int32, mode="r")
    src_meta = json.load(open(args.src + ".meta.json"))
    n = len(off) - 1
    n_val = args.val_count or int(src_meta.get("n_val") or max(50, int(n * args.val_ratio)))
    if not 0 < n_val < n:
        raise SystemExit(f"非法验证集大小 val={n_val}（总样本 {n}）")
    n_train = n - n_val
    assert n_train > 0

    keep = []
    drop_trunc = drop_rep = 0
    for i in range(n_train):
        seg = np.asarray(lab[off[i]:off[i + 1]])
        if not (seg == args.eos_id).any():
            drop_trunc += 1
            continue
        if rep4_tokens(seg) > args.max_rep:
            drop_rep += 1
            continue
        keep.append(i)
    order = keep + list(range(n_train, n))       # 训练集（过滤后）+ 原验证集
    print(f"train {n_train} -> keep {len(keep)} ({len(keep)/n_train*100:.1f}%) | "
          f"drop_trunc={drop_trunc} drop_rep={drop_rep} | val={n_val} (unchanged)")

    offs = [0]
    with open(args.dst + ".ids.i32", "wb") as fi, open(args.dst + ".labels.i32", "wb") as fl:
        for k, i in enumerate(order):
            a, b = int(off[i]), int(off[i + 1])
            fi.write(ids[a:b].tobytes())
            fl.write(lab[a:b].tobytes())
            offs.append(offs[-1] + (b - a))
            if (k + 1) % 50000 == 0:
                print(f"  {k+1:,}/{len(order):,}", flush=True)
    np.asarray(offs, dtype=np.int64).tofile(args.dst + ".offsets.i64")

    meta = {
        "samples": len(order), "n_val": n_val, "tokens": int(offs[-1]),
        "max_seq_len": src_meta.get("max_seq_len", 512),
        "max_samples": src_meta.get("max_samples", 200000),
        "tokenizer": src_meta.get("tokenizer", "Qwen/Qwen2.5-0.5B"),
        "clean": {
            "src": args.src, "drop_truncated": drop_trunc, "drop_high_rep": drop_rep,
            "max_rep": args.max_rep, "eos_id": args.eos_id,
        },
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(meta, open(args.dst + ".meta.json", "w"), ensure_ascii=False, indent=2)
    print(f"完成：{args.dst}  samples={meta['samples']} tokens={meta['tokens']:,} 用时 {meta['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

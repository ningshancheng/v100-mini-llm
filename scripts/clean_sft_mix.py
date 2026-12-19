#!/usr/bin/env python3
"""清洗 SFT v3 混合缓存：去掉吃不到 <|im_end|> 与高复读样本；train/val 都清洗。

与 build_sft_clean.py 的区别：
- build_sft_clean.py 保留 val 原样（为了 v1/v2 val 可比），本脚本用于新数据集，
  必须让 val 和 train 使用同样的过滤标准，否则 val 仍混有截断/高复读样本。
- 输入 cache 的末尾 n_val 条必须是 val（本项目的 build_sft_v3_mix 已保证）。

用法：
    python scripts/clean_sft_mix.py \
        --src cache/sft_mix_raw \
        --dst cache/sft_mix \
        --val-count 3862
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
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--val-count", type=int, required=True)
    ap.add_argument("--max-rep", type=float, default=0.30)
    ap.add_argument("--eos-id", type=int, default=151645)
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
    n_val = args.val_count
    n_train = n - n_val
    assert n_val > 0 and n_train > 0, (n, n_val)

    train_keep, val_keep = [], []
    drop = {"train_trunc": 0, "train_rep": 0, "val_trunc": 0, "val_rep": 0}
    for i in range(n):
        seg = np.asarray(lab[off[i]:off[i + 1]])
        bad_eos = not (seg == args.eos_id).any()
        bad_rep = rep4_tokens(seg) > args.max_rep
        if i < n_train:
            if bad_eos:
                drop["train_trunc"] += 1
            elif bad_rep:
                drop["train_rep"] += 1
            else:
                train_keep.append(i)
        else:
            if bad_eos:
                drop["val_trunc"] += 1
            elif bad_rep:
                drop["val_rep"] += 1
            else:
                val_keep.append(i)

    order = train_keep + val_keep
    print(f"train {n_train:,} -> {len(train_keep):,} | val {n_val:,} -> {len(val_keep):,} | {drop}")

    offs = [0]
    tok = 0
    with open(args.dst + ".ids.i32", "wb") as fi, open(args.dst + ".labels.i32", "wb") as fl:
        for k, i in enumerate(order):
            a, b = int(off[i]), int(off[i + 1])
            fi.write(ids[a:b].tobytes())
            fl.write(lab[a:b].tobytes())
            offs.append(offs[-1] + (b - a))
            tok = offs[-1]
            if (k + 1) % 50000 == 0:
                print(f"  {k+1:,}/{len(order):,}", flush=True)
    np.asarray(offs, dtype=np.int64).tofile(args.dst + ".offsets.i64")

    meta = {
        "samples": len(order),
        "train": len(train_keep),
        "n_val": len(val_keep),
        "tokens": int(offs[-1]),
        "max_seq_len": src_meta.get("max_seq_len", 512),
        "max_samples": src_meta.get("max_samples", 0),
        "tokenizer": src_meta.get("tokenizer", "Qwen/Qwen2.5-0.5B"),
        "clean": {
            "src": args.src,
            "max_rep": args.max_rep,
            "eos_id": args.eos_id,
            "drop": drop,
            "train_kept": len(train_keep),
            "val_kept": len(val_keep),
        },
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(meta, open(args.dst + ".meta.json", "w"), ensure_ascii=False, indent=2)
    print(f"完成：{args.dst} samples={meta['samples']} tokens={meta['tokens']:,} 用时 {meta['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

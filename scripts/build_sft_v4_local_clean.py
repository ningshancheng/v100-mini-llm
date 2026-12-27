#!/usr/bin/env python3
"""SFT v4b：从原始 sft_t2t_mini 重建本地 55 万条数据（清身份 → 删空 assistant → 去评测重叠 → 抽样）。

背景：SFT v4 的 local_550k 含 20,677 行空 assistant（20,845 个空消息），
训练时这些行仍保留 <|im_end|> label，导致 v4 学会在 assistant 段直接输出 EOS；
v4b 重新构建 `local_550k_clean.jsonl`（844,505 → 抽 550,000）后再训。

用法（仓库根目录）：
    python scripts/build_sft_v4_local_clean.py \
        --src data/sft_t2t_mini.jsonl --out data/sft_v4/local_550k_clean.jsonl

计数（2026-12-19 实测）：原始 905,718；身份命中 28,042；空 assistant 33,161；
评测 prompt 重叠 10；剩余 844,505；seed=20261219 抽 550,000。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

IDENTITY_RE = re.compile(r"minimind|jingyaogong", re.I)
EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_eval_prompts.jsonl")


def load_eval_prompts(path: str) -> set:
    out = set()
    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        if rec.get("kind") == "chat":
            for m in rec["messages"]:
                if m.get("role") == "user":
                    out.add(m["content"].strip())
    return out


def has_empty_assistant(conv) -> bool:
    return any(m.get("role") == "assistant" and not (m.get("content") or "").strip()
               for m in conv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/sft_t2t_mini.jsonl")
    ap.add_argument("--out", default="data/sft_v4/local_550k_clean.jsonl")
    ap.add_argument("--eval-prompts", default=EVAL)
    ap.add_argument("--n", type=int, default=550000)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    eval_prompts = load_eval_prompts(args.eval_prompts)
    rng = random.Random(args.seed)
    total = ident = empty = overlap = 0
    kept = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            if IDENTITY_RE.search(line):
                ident += 1
                continue
            d = json.loads(line)
            conv = d.get("conversations", [])
            if has_empty_assistant(conv):
                empty += 1
                continue
            users = [m.get("content", "").strip() for m in conv if m.get("role") == "user"]
            if any(u in eval_prompts for u in users):
                overlap += 1
                continue
            kept.append(line)

    if args.n < len(kept):
        idxs = sorted(rng.sample(range(len(kept)), args.n))
        rows = [kept[i] for i in idxs]
    else:
        rows = kept
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for line in rows:
            f.write(line)
    print(json.dumps({"total": total, "identity_removed": ident,
                      "empty_assistant_removed": empty, "eval_overlap_removed": overlap,
                      "remaining": len(kept), "written": len(rows), "seed": args.seed,
                      "out": args.out}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

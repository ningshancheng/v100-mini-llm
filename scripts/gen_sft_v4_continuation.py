#!/usr/bin/env python3
"""从预训练 token cache 随机抽取 20k 条原始续写数据（raw prompt + completion）。"""
import json
import os
import random
import re
import time

import numpy as np
from transformers import AutoTokenizer

CACHE = os.environ.get("PRETRAIN_CACHE", "cache/tokens_full_qwen.bin")
OUT = os.environ.get("SFT_V4_CONT_OUT", "data/sft_v4/continuation_20k.jsonl")
EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_eval_prompts.jsonl")
TOKENIZER = os.environ.get("TOKENIZER", "Qwen/Qwen2.5-0.5B")

N = 7435269424
WINDOW = 420
N_TARGET = 20000
rng = random.Random(20261219)

eval_prompts = set()
for line in open(EVAL, encoding="utf-8"):
    rec = json.loads(line)
    if rec.get("kind") == "continue":
        eval_prompts.add(rec["prompt"].strip())

tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
ids = np.memmap(CACHE, dtype=np.uint32, mode="r")
# 只抽 [0, N-WINDOW) 内的窗口；避免尾部不足
t0 = time.time()
seen = set()
rows = []
attempts = 0
while len(rows) < N_TARGET and attempts < N_TARGET * 20:
    attempts += 1
    start = rng.randrange(0, N - WINDOW - 1)
    seg = np.asarray(ids[start:start + WINDOW]).astype(np.int64)
    text = tok.decode(seg.tolist(), skip_special_tokens=True)
    text = text.strip()
    if len(text) < 160:
        continue
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff") / max(len(text), 1)
    if cjk < 0.45:
        continue
    # 在 25~110 字符间找句末/换行作为切分点；找不到就按 60 字符切
    cands = [m.start() + 1 for m in re.finditer(r"[。！？；\n]", text)
             if 25 <= m.start() + 1 <= 110]
    if cands:
        pos = rng.choice(cands)
    else:
        pos = min(60, max(25, len(text) // 4))
    prefix = text[:pos].strip()
    completion = text[pos:].strip()
    if len(prefix) < 8 or len(completion) < 80:
        continue
    if any(prefix == ep or prefix.startswith(ep) for ep in eval_prompts):
        continue
    h = hash(prefix) & 0xFFFFFFFF
    if h in seen:
        continue
    seen.add(h)
    rows.append({"kind": "continue", "prompt": prefix, "completion": completion,
                 "source": "pretrain_continuation"})
    if len(rows) % 2000 == 0:
        print(f"{len(rows)}/{N_TARGET} attempts={attempts} {time.time()-t0:.1f}s", flush=True)

print("wrote", len(rows), "attempts", attempts, "seconds", round(time.time() - t0, 1))
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

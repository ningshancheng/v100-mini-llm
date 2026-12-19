#!/usr/bin/env python3
"""对最终 checkpoint 做一次独立评估：验证集 loss / ppl + 生成样例。

用法（在仓库根目录，需要 GPU）：
    python scripts/eval_final.py \
        --ckpt checkpoints_pretrain/ckpt_step305000.pt \
        --cache cache/tokens_qwen.bin --gen 120

说明：
- 验证集切分和训练脚本一致：默认 val_ratio=2%（若 checkpoint 记录了 val_ratio 则以其为准），
  窗口 block_size=512；`--batch-size 4 --val-batches 240` 表示 960 个窗口 / 491,520 token；
- 用 checkpoint 记录的 tokenizer（正式模型为 Qwen2.5-0.5B，词表 151,665）解码；
- val loss 是按 token 平均的交叉熵，ppl = exp(loss)；交叉熵分块计算，避免 151k 词表 OOM。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
_CWD = os.getcwd()          # 参数里的相对路径按仓库根目录解析
sys.path.insert(0, SRC)

import train_gpt_ddp as T  # noqa: E402

PROMPTS = [
    "人工智能的未来是",
    "招聘岗位：",
    "今天天气不错，",
    "Python 中读取文件的正确方式是",
    "《三体》里最让我震撼的一句话是：",
    "深度学习模型训练时如果 loss 突然变成 NaN，通常是因为",
]


@torch.no_grad()
def eval_val(model, loader, dev, max_batches, vocab, loss_chunk=2048):
    model.eval()
    tot, n = torch.zeros((), device=dev), 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x)
            loss = T.chunked_cross_entropy(logits.view(-1, vocab), y.view(-1), loss_chunk)
        tot += loss.float()
        n += 1
    return (tot / max(n, 1)).item()


@torch.no_grad()
def generate(model, tok, prompt, dev, n_gen=120, temp=0.8, top_k=50, seed=0):
    ids = tok.encode(prompt, add_special_tokens=False)
    ids = [tok.eos_token_id] + ids
    cur = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for _ in range(n_gen):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _ = model(cur[:, -model.cfg.block_size:])
            lg = logits[0, -1].float() / temp
            if top_k:
                v, _ = torch.topk(lg, top_k)
                lg[lg < v[-1]] = -float("inf")
            prob = F.softmax(lg, dim=-1).cpu()
            nxt = torch.multinomial(prob, 1, generator=g).item()
            cur = torch.cat([cur, torch.tensor([[nxt]], device=dev)], dim=1)
    out = tok.decode(cur[0, len(ids):].tolist(), skip_special_tokens=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints_pretrain/ckpt_step305000.pt")
    ap.add_argument("--cache", default="cache/tokens_qwen.bin")
    ap.add_argument("--val-batches", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--gen", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--samples", type=int, default=2, help="每个 prompt 采样几次")
    args = ap.parse_args()

    dev = "cuda"
    args.ckpt = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(_CWD, args.ckpt)
    if not os.path.isabs(args.cache):
        args.cache = os.path.join(_CWD, args.cache)
    ck = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False)
    cfg = T.GPTConfig(**ck["config"])
    model = T.GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    model.cfg = cfg
    step = ck["step"]
    val_ratio = float((ck.get("args") or {}).get("val_ratio", 0.02))
    tok_spec = T.checkpoint_tokenizer(ck)
    kind, tok = T.load_tokenizer(tok_spec)
    if kind != "hf":
        raise SystemExit(f"eval_final 目前只支持 HF tokenizer 的 checkpoint（收到 {tok_spec!r}）")

    meta = json.load(open(args.cache + ".meta.json"))
    total = meta["tokens"]
    n_val = max(cfg.block_size * 2, int(total * val_ratio))
    val_ds = T.TokenDataset(args.cache, cfg.block_size, total - n_val, total)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, drop_last=True)
    n_tok = args.val_batches * args.batch_size * cfg.block_size

    print(f"checkpoint : {args.ckpt}（step {step}）")
    print(f"模型       : {cfg.n_layer} 层 / {cfg.n_head} 头 / {cfg.n_embd} 维 / block {cfg.block_size}")
    print(f"参数量     : {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    print(f"tokenizer  : {tok_spec}（词表 {cfg.vocab_size:,}）")
    print(f"验证集     : {n_val:,} token 中取 {n_tok:,} token（{args.val_batches} batch）")

    loss = eval_val(model, val_loader, dev, args.val_batches, cfg.vocab_size, cfg.loss_chunk)
    print(f"\n=== 独立验证 ===")
    print(f"val loss   : {loss:.4f}")
    print(f"perplexity : {math.exp(loss):.2f}")
    print(f"bits/token : {loss / math.log(2):.3f}")

    print(f"\n=== 生成样例（temp={args.temp}, top-k={args.top_k}）===")
    for i, prompt in enumerate(PROMPTS):
        print(f"\n【{prompt}】")
        for s in range(args.samples):
            out = generate(model, tok, prompt, dev, args.gen, args.temp, args.top_k, seed=i * 100 + s)
            print(f"  [{s + 1}] {prompt}{out}")


if __name__ == "__main__":
    main()

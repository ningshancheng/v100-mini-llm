#!/usr/bin/env python3
"""在预训练模型上做 SFT（指令微调），做法对齐 minimind：

    https://github.com/jingyaogong/minimind/blob/master/trainer/train_full_sft.py
    https://github.com/jingyaogong/minimind/blob/master/dataset/lm_dataset.py

三个关键点和预训练不同：
    1. 数据是对话（role/content），用 tokenizer.apply_chat_template 渲染成
       <|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n...<|im_end|>
    2. loss 只对 assistant 回答段计算（其余位置 labels = -100），否则模型会学会复读用户的话
    3. 学习率从 6e-4 降到 1e-5，否则会把预训练学到的东西冲掉

用法（均在仓库根目录执行）：

    # 1) 预处理：jsonl -> 打包的 ids/labels（只跑一次，之后 mmap 读）
    python src/train_gpt_sft.py --prepare --data-path data/sft.jsonl \
        --data-prefix cache/sft --max-samples 0

    # 2) 训练（双卡）
    torchrun --standalone --nproc_per_node=2 src/train_gpt_sft.py \
        --base checkpoints_pretrain/ckpt_step305000.pt \
        --data-prefix cache/sft --out-dir checkpoints_sft --max-steps 58291

    # 3) 冒烟测试
    torchrun --standalone --nproc_per_node=2 src/train_gpt_sft.py \
        --base checkpoints_pretrain/ckpt_step305000.pt \
        --data-prefix cache/sft --max-steps 100 --eval-interval 50

续训说明：--resume 会恢复模型/优化器/学习率调度/GradScaler，并从数据起点重新采样
（不记录 sampler position），因此只保证优化状态连续，不保证数据顺序逐 batch 复原。
"""

# ----------------------------------------------------------------------------
# 来源与许可（Apache-2.0）
# SFT 做法（Qwen chat template、只对 assistant 段算 loss、低学习率）参考了
# minimind（https://github.com/jingyaogong/minimind，Apache-2.0）：
#   trainer/train_full_sft.py、dataset/lm_dataset.py
# 本文件为独立实现，未复制其源码；训练循环、分块加权 CE、数据缓存与
# checkpoint/续训复用本仓库 train_gpt_ddp.py 的工程实现。
# ----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import get_cosine_schedule_with_warmup

import gpu_metrics as G
import train_gpt_ddp as T

IGNORE = -100


# ----------------------------------------------------------------------------
# 1. 预处理：对话 -> (input_ids, labels)
# ----------------------------------------------------------------------------
_TOK = None


def _worker_init(spec: str):
    global _TOK
    _TOK = T.load_tokenizer(spec)[1]


def build_sample(conversations, tok, max_len: int):
    """按 Qwen chat 模板逐条拼 token，并给 assistant 段打标签。

    不能只调 apply_chat_template 再整体 tokenize —— 那样拿不到每段的 token 边界。
    这里分三段编码：<|im_start|>role\\n / content / <|im_end|>\\n，边界天然可知。
    """
    ids, labels = [], []
    for m in conversations:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = m.get("content") or ""
        if role not in ("system", "user", "assistant"):
            continue                      # tool/其它角色这版先跳过
        head = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        tail = tok.encode("<|im_end|>\n", add_special_tokens=False)
        ids += head + body + tail
        if role == "assistant":
            labels += [IGNORE] * len(head) + body + tail    # 只学回答 + 结束符
        else:
            labels += [IGNORE] * (len(head) + len(body) + len(tail))
    ids, labels = ids[:max_len], labels[:max_len]
    if all(v == IGNORE for v in labels):
        return None                        # 截断后没有回答段，丢掉
    return ids, labels


def _encode_one(line_tuple):
    line, max_len = line_tuple
    try:
        d = json.loads(line)
    except Exception:
        return None
    convs = d.get("conversations") or d.get("messages")
    if not convs:
        return None
    return build_sample(convs, _TOK, max_len)


def prepare(args):
    out_dir = os.path.dirname(os.path.abspath(args.data_prefix))
    os.makedirs(out_dir, exist_ok=True)
    ids_path = args.data_prefix + ".ids.i32"
    lab_path = args.data_prefix + ".labels.i32"
    off_path = args.data_prefix + ".offsets.i64"
    if all(os.path.exists(p) for p in (ids_path, lab_path, off_path)) and not args.force:
        print(f"[sft] 已存在预处理结果，跳过：{args.data_prefix}.*")
        return

    t0 = time.time()
    offsets = [0]
    n_ok = n_bad = n_tok = 0
    with open(ids_path, "wb") as fi, open(lab_path, "wb") as fl:
        def consume(results):
            nonlocal n_ok, n_bad, n_tok
            for r in results:
                if r is None:
                    n_bad += 1
                    continue
                ids, labels = r
                fi.write(np.asarray(ids, dtype=np.int32).tobytes())
                fl.write(np.asarray(labels, dtype=np.int32).tobytes())
                offsets.append(offsets[-1] + len(ids))
                n_ok += 1
                n_tok += len(ids)
                if n_ok % 20000 == 0:
                    print(f"[sft] 已处理 {n_ok:,} 条，{n_tok:,} token", end="\r", flush=True)

        def lines():
            with open(args.data_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if args.max_samples and i >= args.max_samples:
                        break
                    yield (line, args.block_size)

        if args.workers > 1:
            import multiprocessing as mp
            with mp.Pool(args.workers, initializer=_worker_init,
                         initargs=(args.tokenizer,)) as pool:
                consume(pool.imap(_encode_one, lines(), chunksize=64))
        else:
            _worker_init(args.tokenizer)
            consume(map(_encode_one, lines()))

    np.asarray(offsets, dtype=np.int64).tofile(off_path)   # 不用 np.save，避免多出 .npy 后缀
    meta = {"samples": n_ok, "skipped": n_bad, "tokens": n_tok,
            "max_seq_len": args.block_size, "max_samples": args.max_samples,
            "tokenizer": args.tokenizer, "seconds": round(time.time() - t0, 1)}
    with open(args.data_prefix + ".meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n[sft] 完成：{n_ok:,} 条可用 / {n_bad:,} 条丢弃，"
          f"共 {n_tok:,} token，用时 {meta['seconds']}s")


# ----------------------------------------------------------------------------
# 2. 数据集
# ----------------------------------------------------------------------------
class SFTDataset(Dataset):
    def __init__(self, prefix: str, lo: int, hi: int):
        self.ids = np.memmap(prefix + ".ids.i32", dtype=np.int32, mode="r")
        self.labels = np.memmap(prefix + ".labels.i32", dtype=np.int32, mode="r")
        self.offsets = np.fromfile(prefix + ".offsets.i64", dtype=np.int64)
        self.lo, self.hi = lo, hi

    def __len__(self):
        return self.hi - self.lo

    def __getitem__(self, i):
        k = self.lo + i
        a, b = int(self.offsets[k]), int(self.offsets[k + 1])
        ids = np.asarray(self.ids[a:b], dtype=np.int64)
        lab = np.asarray(self.labels[a:b], dtype=np.int64)
        return torch.from_numpy(ids), torch.from_numpy(lab)


def make_collate(pad_id: int, block_size: int):
    def collate(batch):
        # 右移一位：用前 n-1 个预测后 n-1 个
        xs = [ids[:-1] for ids, _ in batch]
        ys = [lab[1:] for _, lab in batch]
        L = max(x.size(0) for x in xs)
        L = min(L, block_size - 1)
        xb = torch.full((len(xs), L), pad_id, dtype=torch.long)
        yb = torch.full((len(ys), L), IGNORE, dtype=torch.long)
        for r, (x, y) in enumerate(zip(xs, ys)):
            n = min(x.size(0), L)
            xb[r, :n] = x[:n]
            yb[r, :n] = y[:n]
        return xb, yb
    return collate


# ----------------------------------------------------------------------------
# 3. 训练
# ----------------------------------------------------------------------------
def weighted_sft_loss(logits, targets, eos_id=151645, eos_weight=1.0, chunk_rows=2048,
                      ignore_index=IGNORE):
    """SFT 交叉熵，对 <|im_end|> 位置加权（eos_weight>1 时让模型更愿意收尾）。

    与 chunked_cross_entropy 同样分块算，避免 15 万词表 upcast 爆显存。
    eos_weight=1.0 时与普通 mean CE 完全等价。
    """
    n = logits.size(0)
    total = logits.new_zeros((), dtype=torch.float32)
    denom = 0.0
    for i in range(0, n, chunk_rows):
        lg = logits[i:i + chunk_rows].float()
        tg = targets[i:i + chunk_rows]
        valid = tg != ignore_index
        if not valid.any():
            continue
        per = F.cross_entropy(lg, tg, reduction="none", ignore_index=ignore_index)
        w = torch.ones_like(per)
        if eos_weight != 1.0:
            w[tg == eos_id] = eos_weight
        w = w * valid
        total = total + (per * w)[valid].sum()
        denom += w[valid].sum()
    return total / max(denom, 1.0)


@torch.no_grad()
def evaluate(model, loader, dev, max_batches, world):
    model.eval()
    tot = torch.zeros((), device=dev)
    cnt = torch.zeros((), device=dev)
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, loss = model(x, targets=y)
        n = int((y != IGNORE).sum())
        tot += loss.detach().float() * n
        cnt += n
    if world > 1:
        dist.all_reduce(tot)
        dist.all_reduce(cnt)
    model.train()
    return (tot / cnt.clamp(min=1)).item()


def run(args):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    main = rank == 0

    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group(backend="nccl", init_method="env://")
        dist.barrier(device_ids=[local])
    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True

    # ---- 从预训练权重初始化 ----
    ck = torch.load(args.base, map_location="cpu", mmap=True, weights_only=False)
    saved = ck.get("config", {})
    vocab_size, _ = T.tokenizer_info(args.tokenizer)
    if saved.get("vocab_size") not in (None, vocab_size):
        raise SystemExit(f"词表不匹配：checkpoint {saved['vocab_size']} vs {vocab_size}")
    cfg = T.GPTConfig(block_size=args.block_size, n_layer=saved["n_layer"],
                      n_head=saved["n_head"], n_embd=saved["n_embd"],
                      dropout=args.dropout, vocab_size=vocab_size,
                      loss_chunk=args.loss_chunk)
    model = T.GPT(cfg)
    model.load_state_dict(ck["model"])
    del ck
    model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    if args.compile:
        model = torch.compile(model)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], output_device=local)

    # ---- 数据 ----
    meta = json.load(open(args.data_prefix + ".meta.json"))
    n_all = meta["samples"]
    n_val = int(meta.get("n_val") or max(50, int(n_all * args.val_ratio)))
    train_ds = SFTDataset(args.data_prefix, 0, n_all - n_val)
    val_ds = SFTDataset(args.data_prefix, n_all - n_val, n_all)
    kind, tok = T.load_tokenizer(args.tokenizer)
    if kind != "hf":
        raise SystemExit("SFT 需要 Qwen/HF chat tokenizer（<|im_start|>/<|im_end|> 模板），不能使用 gpt2/tiktoken")
    pad_id = tok.eos_token_id or 0
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or int(eos_id) < 0 or int(eos_id) >= vocab_size:
        raise SystemExit(f"tokenizer {args.tokenizer!r} 中没有可用的 <|im_end|> token")
    eos_id = int(eos_id)

    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                 shuffle=True, drop_last=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                        collate_fn=make_collate(pad_id, args.block_size),
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0,
                        drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=make_collate(pad_id, args.block_size),
                            num_workers=args.num_workers, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    # ---- 续训：恢复权重 / 优化器 / 学习率调度 / 梯度缩放器 ----
    start_step = 1
    if args.resume:
        rpath = args.resume
        if os.path.isdir(rpath):
            rpath = os.path.join(rpath, "sft_latest.pt")
        if not os.path.exists(rpath):
            raise SystemExit(f"找不到 SFT checkpoint：{rpath}")
        ck2 = torch.load(rpath, map_location=dev, weights_only=False)
        raw = model.module if hasattr(model, "module") else model
        raw = getattr(raw, "_orig_mod", raw)
        raw.load_state_dict(ck2["model"])
        opt.load_state_dict(ck2["optimizer"])
        sched.load_state_dict(ck2["scheduler"])
        if "scaler" in ck2:
            scaler.load_state_dict(ck2["scaler"])
        start_step = int(ck2["step"]) + 1
        if main:
            print(f"续训      : {rpath} → 从 step {start_step} 开始"
                  f"（checkpoint 停在 {ck2['step']}，lr={sched.get_last_lr()[0]:.2e}）", flush=True)
        del ck2

    if main:
        print("=" * 72)
        print(f"设备      : {world} × {torch.cuda.get_device_name(dev)}")
        print(f"基座      : {args.base}")
        print(f"参数量    : {n_params / 1e6:.1f}M | block={args.block_size}")
        print(f"数据      : {n_all:,} 条对话（train {len(train_ds):,} / val {n_val:,}）"
              f"，{meta['tokens']:,} token")
        print(f"超参      : lr={args.lr} | batch={args.batch_size}×{world} | "
              f"steps={args.max_steps} | warmup={args.warmup_steps} | "
              f"eos_weight={args.eos_weight}")
        print("=" * 72)

    os.makedirs(args.out_dir, exist_ok=True)
    model.train()
    it = iter(loader)
    epoch = 0
    loss_acc = torch.zeros((), device=dev)
    steps_since_log = 0
    done = 0
    pure = 0.0
    t_mark = time.perf_counter()

    def next_batch():
        nonlocal it, epoch
        try:
            return next(it)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            it = iter(loader)
            return next(it)

    def save(step):
        raw = model.module if hasattr(model, "module") else model
        raw = getattr(raw, "_orig_mod", raw)
        torch.save({"step": step, "model": raw.state_dict(),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "config": cfg.__dict__,
                    "args": vars(args), "stage": "sft"},
                   os.path.join(args.out_dir, f"sft_step{step}.pt"))
        torch.save({"step": step, "model": raw.state_dict(),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "config": cfg.__dict__,
                    "args": vars(args), "stage": "sft"},
                   os.path.join(args.out_dir, "sft_latest.pt"))
        print(f"  [save] {args.out_dir}/sft_step{step}.pt", flush=True)

    for step in range(start_step, args.max_steps + 1):
        x, y = next_batch()
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if args.eos_weight != 1.0:
                logits, _ = model(x)
                loss = weighted_sft_loss(logits.view(-1, logits.size(-1)),
                                         y.view(-1), eos_id, args.eos_weight,
                                         args.loss_chunk)
                del logits
            else:
                _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()

        loss_acc += loss.detach().float()
        steps_since_log += 1
        done += 1

        if step % args.log_interval == 0 or step == args.max_steps:
            dt = time.perf_counter() - t_mark
            t_mark = time.perf_counter()
            pure += dt
            if main:
                ntok = steps_since_log * args.batch_size * world * args.block_size
                print(f"step {step:6d}/{args.max_steps} | "
                      f"loss {loss_acc.item() / steps_since_log:.4f} | "
                      f"lr {sched.get_last_lr()[0]:.2e} | "
                      f"{ntok / dt:,.0f} tok/s | {dt / steps_since_log * 1000:.0f} ms/step",
                      flush=True)
                if args.gpu_log:
                    G.append(args.gpu_log, step)
            loss_acc.zero_()
            steps_since_log = 0

        if args.eval_interval and step % args.eval_interval == 0:
            v = evaluate(model, val_loader, dev, args.eval_batches, world)
            if main:
                print(f"  [eval] step {step} val_loss {v:.4f}", flush=True)
            t_mark = time.perf_counter()

        if args.save_interval and (step % args.save_interval == 0 or step == args.max_steps):
            if main:
                save(step)
            if world > 1:
                dist.barrier(device_ids=[local])
            t_mark = time.perf_counter()

    if main:
        print("-" * 72)
        print(f"完成：{done} 步 | 纯训练 {pure / 60:.1f} 分钟 | "
              f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB/卡")
    if world > 1:
        dist.barrier(device_ids=[local])
        dist.destroy_process_group()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SFT：在预训练模型上做指令微调")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--data-path", default="data/sft.jsonl")
    p.add_argument("--data-prefix", default="cache/sft")
    p.add_argument("--max-samples", type=int, default=200000, help="0 = 全部")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="强制重新预处理")

    p.add_argument("--base", default="checkpoints_pretrain/ckpt_latest.pt")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.0, help="SFT 一般关掉 dropout")
    p.add_argument("--loss-chunk", type=int, default=2048)

    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=7300)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=30)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--resume", default="",
                   help="从 SFT checkpoint 续训：文件路径，或目录（自动取 sft_latest.pt）")
    p.add_argument("--out-dir", default="checkpoints_sft")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--gpu-log", default="", help="GPU 指标 csv（默认关闭）")
    p.add_argument("--eos-weight", type=float, default=1.0,
                   help="对 <|im_end|> 预测位置的 loss 权重（1.0=不加权；v2 用 3.0）")
    p.add_argument("--seed", type=int, default=1024)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.prepare:
        prepare(args)
        return 0
    if not os.path.exists(args.data_prefix + ".meta.json"):
        print(f"缺少预处理数据 {args.data_prefix}.*，先跑：\n"
              f"  python train_gpt_sft.py --prepare --max-samples {args.max_samples}")
        return 1
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

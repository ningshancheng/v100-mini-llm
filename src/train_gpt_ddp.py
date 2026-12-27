#!/usr/bin/env python3
"""双卡 DDP 训练脚本（2×V100-SXM2-16GB 实测配置）。

为什么单独成脚本、而不是塞进 notebook：
    DDP 要求每张卡一个独立进程。在 Jupyter 里 fork 多进程，只要之前跑过任何
    用到 GPU 的 cell，子进程就会报 "Cannot re-initialize CUDA in forked
    subprocess"（accelerate.notebook_launcher 的文档也明确要求调用前碰都别碰
    设备）。用 torchrun 起全新进程最稳，notebook 只负责传参、启动、看日志。

用法：

    # 以下命令都在仓库根目录执行
    # 1) 预处理：jsonl -> token 流缓存（只需跑一次，之后训练直接 mmap）
    python src/train_gpt_ddp.py --prepare --data-path data/corpus.jsonl \
        --cache cache/tokens.bin --max-lines 0

    # 2) 双卡训练
    torchrun --standalone --nproc_per_node=2 src/train_gpt_ddp.py \
        --cache cache/tokens.bin --out-dir checkpoints_gpt \
        --max-steps 3000 --per-device-batch-size 24 --grad-accum 2

    # 3) 单卡对照（同一份代码，只改进程数）
    torchrun --standalone --nproc_per_node=1 src/train_gpt_ddp.py --max-steps 50

实测吞吐（block_size=512、120M 参数，GPT-2 词表）：
    单卡 fp32 原始版 bs=12   约  1.8 万 tok/s  MFU 10%
    单卡 fp16 融合注意力 bs=24  约  7.5 万 tok/s  MFU 43%
    双卡 fp16 融合注意力 bs=24  约 13.6 万 tok/s  MFU 39%
"""

# ----------------------------------------------------------------------------
# 来源与许可（Apache-2.0）
# 模型结构（GPTConfig / CausalSelfAttention / FeedForward / Block / GPT）改编自
# bbruceyuan/LLMs-Zero-to-Hero 的教学 notebook：
#   https://github.com/bbruceyuan/LLMs-Zero-to-Hero/blob/master/src/video/build_gpt.ipynb
#   作者：chaofa（bbruceyuan）；许可：Apache License 2.0
# 主要修改（相对上游教学版）：
#   - 单卡教学循环 → 双卡 DDP + 梯度累积 + 混合精度；
#   - 12 个单头注意力循环 → 一次 QKV 投影 + F.scaled_dot_product_attention；
#   - 新增分块交叉熵、uint16/uint32 token 缓存与 mmap、Qwen 分词器支持、
#     checkpoint/续训、--stop-step、torch.compile、吞吐/MFU/显存统计与 gpu_metrics 采样。
# 完整来源与数据许可见仓库根目录 NOTICE.md。
# ----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import array
import json
import os as _os
# 必须在 import transformers 之前设置，huggingface_hub 在导入时读取该变量
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import math
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import gpu_metrics as G
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import get_cosine_schedule_with_warmup

VOCAB_SIZE = 50257
EOS_TEXT = "<|endoftext|>"


# ----------------------------------------------------------------------------
# 模型：和 notebook 里的教学版同构，仅把 12 个单头注意力循环换成融合版
# ----------------------------------------------------------------------------
@dataclass
class GPTConfig:
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    vocab_size: int = VOCAB_SIZE
    loss_chunk: int = 2048          # 分块算交叉熵的行数，词表大时防止 OOM
    tie_embeddings: bool = False    # 共享 token embedding 与 lm_head（32k 方案开启）

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head


class CausalSelfAttention(nn.Module):
    """QKV 一次线性 + SDPA 融合。数学上等价于 12 个单头注意力的拼接。"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head = config.n_head
        self.head_size = config.head_size
        self.dropout = config.dropout

    def forward(self, x):
        b, t, c = x.size()
        q, k, v = self.c_attn(x).split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_size).transpose(1, 2)
        # is_causal=True 内部用上三角掩码，且不会出现 float('-inf') 参与 fp16 反传
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.att = CausalSelfAttention(config)
        self.ffn = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.att(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


def chunked_cross_entropy(logits, targets, chunk_rows: int = 2048,
                          ignore_index: int = -100):
    """分块计算交叉熵，支持 ignore_index（SFT 只对 assistant 段算 loss）。

    Qwen 词表 15 万时，logits 形状是 (B*T, 151936)，直接 F.cross_entropy 会先
    把它整体 upcast 成 fp32（bs24×512×151936×4 ≈ 7.5 GB），必然 OOM。
    分块后每次只 upcast 2048 行，峰值降到约 1.2 GB。

    ignore_index=-100 的位置（system/user 段、padding）不计入 loss，也不计入分母。
    预训练时 labels 全是合法 token id，行为与之前完全一致。
    """
    n = logits.size(0)
    total = logits.new_zeros((), dtype=torch.float32)
    valid = 0
    for i in range(0, n, chunk_rows):
        t = targets[i: i + chunk_rows]
        total = total + F.cross_entropy(
            logits[i: i + chunk_rows], t, reduction="sum", ignore_index=ignore_index)
        valid += int((t != ignore_index).sum())
    return total / max(valid, 1)


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding_table.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        x = self.token_embedding_table(idx)
        x = x + self.position_embedding_table(torch.arange(t, device=idx.device))
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = chunked_cross_entropy(logits.view(-1, logits.size(-1)),
                                     targets.view(-1), self.config.loss_chunk)
        return logits, loss


# ----------------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------------
class TokenDataset(Dataset):
    """直接在 uint16 token 流上滑窗，mmap 读取，不占内存。"""

    def __init__(self, path: str, block_size: int, lo: int, hi: int):
        if path.endswith(".bin"):     # 流式写出的裸 token 文件
            meta = json.load(open(path + ".meta.json"))
            self.arr = np.memmap(path, dtype=np.uint32 if meta["vocab_size"] > 65535 else np.uint16,
                                 mode="r")
        else:
            self.arr = np.load(path, mmap_mode="r")
        self.block_size = block_size
        self.lo, self.hi = lo, hi

    def __len__(self) -> int:
        return max(0, (self.hi - self.lo) // (self.block_size + 1))

    def __getitem__(self, i: int):
        s = self.lo + i * (self.block_size + 1)
        chunk = np.asarray(self.arr[s: s + self.block_size + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


# tiktoken 编码器放在进程级全局，避免每个 chunk 重建
_ENC = None


def load_tokenizer(spec: str):
    """返回 (类型, 分词器对象)。spec 为 "gpt2" 时用 tiktoken，否则当作 HF 模型路径。

    国内网络访问 huggingface.co 基本不通，默认走 hf-mirror；如果本地已经缓存过，
    直接离线加载，避免每个进程都去重试网络（8 个 worker 重试能把预处理拖慢十倍）。
    """
    spec = spec or "gpt2"      # 换词表之前的 checkpoint 没有这个字段
    if spec in ("gpt2", "tiktoken", "tiktoken:gpt2"):
        import tiktoken
        return ("tiktoken", tiktoken.get_encoding("gpt2"))
    from transformers import AutoTokenizer
    try:   # 已缓存过就直接离线加载，避免每个 worker 重试网络
        return ("hf", AutoTokenizer.from_pretrained(spec, local_files_only=True))
    except Exception:
        return ("hf", AutoTokenizer.from_pretrained(spec))


def checkpoint_tokenizer(ck: dict) -> str:
    """从 checkpoint 推断 tokenizer：优先记录值，否则按词表大小判断。

    早期 GPT-2 词的 checkpoint 没有保存 args.tokenizer（vocab=50,257），
    不能默认成 Qwen；正式 6L/12L/16L/SFT 检查点使用 Qwen2.5-0.5B（vocab=151,665）。
    """
    spec = (ck.get("args") or {}).get("tokenizer")
    if spec:
        return spec
    cfg = ck.get("config") or {}
    return "gpt2" if cfg.get("vocab_size") == 50257 else "Qwen/Qwen2.5-0.5B"


def tokenizer_info(spec: str):
    """返回 (vocab_size, eos_token_id)。"""
    kind, tok = load_tokenizer(spec)
    if kind == "tiktoken":
        return tok.n_vocab, tok.encode(EOS_TEXT, allowed_special={EOS_TEXT})[0]
    return len(tok), tok.eos_token_id


_TOK = None


def _worker_init(spec: str):
    global _TOK
    _TOK = load_tokenizer(spec)


def _encode_chunk(texts):
    kind, tok = _TOK
    if kind == "tiktoken":
        eos = tok.encode(EOS_TEXT, allowed_special={EOS_TEXT})[0]
        out = []
        for t in texts:
            out.extend(tok.encode(t))
            out.append(eos)
        return out
    eos = tok.eos_token_id
    out = []
    for t in texts:
        out.extend(tok.encode(t, add_special_tokens=False))
        out.append(eos)
    return out


def _line_batches(path: str, max_lines: int, batch_size: int = 500):
    """按批产出文本行，不把整份语料读进内存。

    32 GB 语料全量读成 Python str 列表要 30 GB+ 内存，必须流式处理。
    """
    buf, n = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if max_lines and n >= max_lines:
                break
            try:
                buf.append(json.loads(line)["text"])
            except Exception:
                continue
            n += 1
            if len(buf) >= batch_size:
                yield buf
                buf = []
    if buf:
        yield buf


def prepare_tokens(args):
    """jsonl -> uint16 npy。多进程 tokenize（单线程约 7 万 token/s）。

    内存占用只跟"最终 token 数"有关：array('H') 是 2 字节/token，
    9 亿 token 的缓存也只占 1.8 GB 内存。gpt2 词表 50257 < 65535，uint16 安全。
    """
    path = args.cache
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[prepare] 缓存已存在，跳过：{path}")
        return
    vocab_size, _ = tokenizer_info(args.tokenizer)
    typecode = "I" if vocab_size > 65535 else "H"   # Qwen 词表 15 万，uint16 装不下
    arr_dtype = np.uint32 if vocab_size > 65535 else np.uint16
    print(f"[prepare] 分词器 {args.tokenizer} | vocab={vocab_size:,} | 缓存 dtype={np.dtype(arr_dtype).name}")
    t0 = time.time()
    stream_write = path.endswith(".bin")      # .bin：边算边写盘，内存占用恒定
    buf = array.array(typecode)
    writer = open(path, "wb") if stream_write else None
    np_dt = np.dtype(arr_dtype)
    total_tokens = 0
    n_chunk = 0

    def consume(parts):
        nonlocal n_chunk, total_tokens
        for part in parts:
            n_chunk += 1
            if stream_write:
                writer.write(np.asarray(part, dtype=np_dt).tobytes())
                total_tokens += len(part)
            else:
                buf.extend(part)
                total_tokens = len(buf)
            if n_chunk % 20 == 0:
                print(f"[prepare] 已处理 {n_chunk * 500:,} 行，"
                      f"累计 {total_tokens:,} tokens", end="\r", flush=True)

    batches = _line_batches(args.data_path, args.max_lines)
    if args.tokenize_workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.tokenize_workers, initializer=_worker_init,
                     initargs=(args.tokenizer,)) as pool:
            consume(pool.imap(_encode_chunk, batches))
    else:
        _worker_init(args.tokenizer)
        consume(map(_encode_chunk, batches))
    print(f"\n[prepare] 读完 {n_chunk * 500:,} 行（含尾部不足 500 行的一批）")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if stream_write:
        writer.close()
        n_tokens = os.path.getsize(path) // np_dt.itemsize
        nbytes = os.path.getsize(path)
    else:
        arr = np.frombuffer(buf, dtype=arr_dtype)
        np.save(path, arr)
        n_tokens, nbytes = int(len(arr)), int(arr.nbytes)
    meta = {"tokens": int(n_tokens), "max_lines": args.max_lines,
            "dtype": np.dtype(arr_dtype).name, "format": "bin" if stream_write else "npy",
            "lines": n_chunk * 500, "bytes": nbytes,
            "tokenizer": args.tokenizer, "vocab_size": vocab_size,
            "seconds": round(time.time() - t0, 1)}
    with open(path + ".meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[prepare] 写入 {path}：{meta['tokens']:,} tokens，"
          f"{nbytes / 2**30:.1f} GB，用时 {meta['seconds']}s")


# ----------------------------------------------------------------------------
# 训练
# ----------------------------------------------------------------------------
def build_loaders(args, rank: int, world: int):
    if args.cache.endswith(".bin"):
        meta = json.load(open(args.cache + ".meta.json"))
        total = int(meta["tokens"])
    else:
        total = int(np.load(args.cache, mmap_mode="r").shape[0])
    n_val = max(args.block_size * 2, int(total * args.val_ratio))
    train_ds = TokenDataset(args.cache, args.block_size, 0, total - n_val)
    val_ds = TokenDataset(args.cache, args.block_size, total - n_val, total)

    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                       shuffle=True, drop_last=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank,
                                     shuffle=False, drop_last=False)

    common = dict(num_workers=args.num_workers, pin_memory=True,
                  persistent_workers=args.num_workers > 0,
                  prefetch_factor=4 if args.num_workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_size=args.per_device_batch_size,
                              sampler=train_sampler, drop_last=True, **common)
    val_loader = DataLoader(val_ds, batch_size=args.per_device_batch_size,
                            sampler=val_sampler, drop_last=False, **common)
    return train_loader, val_loader, len(train_ds), len(val_ds)


@torch.no_grad()
def evaluate(model, loader, dev, max_batches: int, world: int, dtype: str = "fp16") -> float:
    model.eval()
    tot = torch.zeros((), device=dev)
    cnt = torch.zeros((), device=dev)
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dtype == "fp16"):
            _, loss = model(x, targets=y)
        tot += loss.detach().to(torch.float32) * y.numel()
        cnt += y.numel()
    if world > 1:
        dist.all_reduce(tot)
        dist.all_reduce(cnt)
    model.train()
    return (tot / cnt).item()


def run(args):
    import signal
    stop = {"flag": False}

    def _on_term(signum, frame):
        stop["flag"] = True          # 只置标记，让主循环把当前 step 跑完再存盘

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = rank == 0

    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group(backend="nccl", init_method="env://")
        dist.barrier(device_ids=[local_rank])

    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

    vocab_size, _ = tokenizer_info(args.tokenizer)
    cfg = GPTConfig(block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
                    vocab_size=vocab_size, loss_chunk=args.loss_chunk,
                    tie_embeddings=args.tie_embeddings)
    model = GPT(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if args.compile:
        model = torch.compile(model)
        if is_main:
            print("torch.compile 已启用（第一个 step 会花 1-2 分钟编译）", flush=True)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank)

    train_loader, val_loader, n_train, n_val = build_loaders(args, rank, world)
    tokens_per_step = (world * args.per_device_batch_size * args.grad_accum
                       * args.block_size)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=args.weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup_steps, args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "fp16")

    # ---- 续训：恢复权重 / 优化器 / 学习率调度 / 梯度缩放器 ----
    start_step = 1
    if args.resume:
        path = args.resume
        if os.path.isdir(path):
            path = os.path.join(path, "ckpt_latest.pt")
        if not os.path.exists(path):
            raise SystemExit(f"找不到 checkpoint：{path}")
        ck = torch.load(path, map_location=dev, weights_only=False)
        saved_cfg = ck.get("config", {})
        for k in ("block_size", "n_layer", "n_head", "n_embd"):
            if saved_cfg.get(k) is not None and saved_cfg[k] != getattr(cfg, k):
                raise SystemExit(
                    f"配置不匹配：{k} checkpoint={saved_cfg[k]} 命令行={getattr(cfg, k)}")
        raw = model.module if hasattr(model, "module") else model
        raw = getattr(raw, "_orig_mod", raw)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])   # 余弦曲线接着走，不会重置 lr
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"]) + 1
        saved_max = (ck.get("args") or {}).get("max_steps")
        if is_main:
            print(f"续训      : {path} → 从 step {start_step} 开始"
                  f"（checkpoint 停在 {ck['step']}，lr={sched.get_last_lr()[0]:.2e}）", flush=True)
            if saved_max and saved_max != args.max_steps:
                print(f"⚠️ 总步数变了：checkpoint 是 {saved_max}，这次是 {args.max_steps}，"
                      f"余弦曲线会被拉伸", flush=True)
        del ck

    if is_main:
        print("=" * 72, flush=True)
        print(f"设备      : {world} × {torch.cuda.get_device_name(dev)}", flush=True)
        print(f"参数量    : {n_params / 1e6:.1f}M | block={args.block_size}", flush=True)
        print(f"数据      : train {n_train:,} 样本 / val {n_val:,} 样本", flush=True)
        print(f"每步 token: {tokens_per_step:,} "
              f"(= {args.per_device_batch_size} × {args.grad_accum} × {world} × {args.block_size})",
              flush=True)
        print(f"精度      : {args.dtype} | lr={args.lr} | warmup={args.warmup_steps}", flush=True)
        print("=" * 72, flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    batches_per_epoch = len(train_loader)
    start_epoch = (start_step - 1) // batches_per_epoch
    skip_batches = ((start_step - 1) % batches_per_epoch) * args.grad_accum
    if skip_batches and os.environ.get("NO_FAST_FORWARD") == "1":
        # 只影响"数据顺序是否与断点前完全一致"，不影响收敛；断点续训可省掉 20+ 分钟空转
        if is_main:
            print(f"跳过快进  : NO_FAST_FORWARD=1，从 epoch {start_epoch} 的 batch 0 直接开始", flush=True)
        skip_batches = 0
    train_loader.sampler.set_epoch(start_epoch)
    it = iter(train_loader)
    epoch = start_epoch
    if skip_batches:
        for k in range(skip_batches):
            next(it)          # 只取数据、不做计算，把数据位置对回原处
            if is_main and k and k % 50000 == 0:
                print(f"  快进中… {k:,}/{skip_batches:,} batch", flush=True)
        if is_main:
            print(f"快进      : 跳过本 epoch 前 {skip_batches:,} 个 batch", flush=True)

    def next_batch():
        nonlocal it, epoch
        try:
            return next(it)
        except StopIteration:
            epoch += 1
            train_loader.sampler.set_epoch(epoch)
            it = iter(train_loader)
            return next(it)

    model.train()
    loss_acc = torch.zeros((), device=dev)
    done_tokens = 0
    pure_time = 0.0          # 只统计"算训练"的时间，不含 eval / 存盘
    steps_since_log = 0
    t_mark = time.perf_counter()

    def save_ckpt(step):
        """只在 rank0 写盘，并只保留最近 keep_last 个分步 checkpoint。"""
        raw = model.module if hasattr(model, "module") else model
        raw = getattr(raw, "_orig_mod", raw)
        ckpt = {"step": step, "model": raw.state_dict(),
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "config": asdict(cfg), "args": vars(args)}
        for name in (f"ckpt_step{step}.pt", "ckpt_latest.pt"):
            torch.save(ckpt, os.path.join(args.out_dir, name))
        olds = sorted(
            (f for f in os.listdir(args.out_dir)
             if f.startswith("ckpt_step") and f.endswith(".pt")),
            key=lambda f: int(f[len("ckpt_step"):-3]),
        )[:-args.keep_last] if args.keep_last > 0 else []
        for f in olds:
            os.remove(os.path.join(args.out_dir, f))
        print(f"  [save] {args.out_dir}/ckpt_step{step}.pt", flush=True)

    warmup_steps_skip = 1 if args.compile else 0   # 编译发生在第一步，别污染吞吐

    # 计时口径：只累加"单个 step 的墙钟时间"，eval / 存盘天然被排除在外
    window_time = 0.0     # 当前日志窗口内累计的 step 时间
    window_steps = 0      # 当前日志窗口内的步数

    step = start_step - 1
    for step in range(start_step, args.max_steps + 1):
        t_step = time.perf_counter()
        for micro in range(args.grad_accum):
            x, y = next_batch()
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.dtype == "fp16"):
                _, loss = model(x, targets=y)
            # 梯度累积期间只在本卡累积，最后 micro-batch 才做 DDP allreduce。
            # 数学上与每个 micro-batch 都 allreduce 等价（都是对同一批 token 的梯度和），
            # 但把每步的 allreduce 次数从 grad_accum 次降到 1 次，省通信时间。
            if world > 1 and micro < args.grad_accum - 1:
                with model.no_sync():
                    scaler.scale(loss / args.grad_accum).backward()
            else:
                scaler.scale(loss / args.grad_accum).backward()
            loss_acc += loss.detach().float()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step_dt = time.perf_counter() - t_step

        if step > warmup_steps_skip:
            window_time += step_dt
            window_steps += 1
            pure_time += step_dt
            done_tokens += tokens_per_step
        else:
            loss_acc.zero_()
            continue

        if step % args.log_interval == 0 or step == args.max_steps:
            if is_main:
                tps = window_steps * tokens_per_step / window_time
                print(f"step {step:6d}/{args.max_steps} | "
                      f"loss {loss_acc.item() / (window_steps * args.grad_accum):.4f} | "
                      f"lr {sched.get_last_lr()[0]:.2e} | "
                      f"{tps:,.0f} tok/s | {window_time / window_steps * 1000:.0f} ms/step",
                      flush=True)
                if args.gpu_log:
                    G.append(args.gpu_log, step)
            loss_acc.zero_()
            window_time, window_steps = 0.0, 0

        if args.eval_interval and step % args.eval_interval == 0:
            if world > 1:
                dist.barrier(device_ids=[local_rank])
            v = evaluate(model, val_loader, dev, args.eval_batches, world, args.dtype)
            if world > 1:
                dist.barrier(device_ids=[local_rank])
            if is_main:
                print(f"  [eval] step {step} val_loss {v:.4f}", flush=True)

        if args.save_interval and (step % args.save_interval == 0 or step == args.max_steps):
            if is_main:
                save_ckpt(step)
            if world > 1:
                dist.barrier(device_ids=[local_rank])

        if args.stop_step and step >= args.stop_step:
            # 预算实验：到达指定步数后存盘退出；lr 仍按 --max-steps 的余弦曲线，
            # 因此同一步的 lr 和同配方训练的完全一致，val_loss 可直接横向对比。
            already_saved = bool(args.save_interval) and (
                step % args.save_interval == 0 or step == args.max_steps)
            if is_main:
                if not already_saved:
                    save_ckpt(step)
                print(f"到达 --stop-step {step}，已存盘退出（可 --resume 续训）", flush=True)
            if world > 1:
                dist.barrier(device_ids=[local_rank])
            break

        if stop["flag"]:                   # 收到暂停信号：存盘后干净退出
            if is_main:
                save_ckpt(step)
                print(f"收到停止信号，已在 step {step} 存盘，可用 --resume 续训", flush=True)
            if world > 1:
                dist.barrier(device_ids=[local_rank])
            break

    torch.cuda.synchronize()
    if world > 1:
        dist.barrier(device_ids=[local_rank])

    if is_main:
        peak = torch.cuda.max_memory_allocated() / 2**30
        print("-" * 72, flush=True)
        print(f"完成：{step} 步 / {done_tokens:,} tokens | "
              f"纯训练 {pure_time / 60:.1f} 分钟 | 平均 {done_tokens / max(pure_time, 1e-9):,.0f} tok/s | "
              f"显存峰值 {peak:.2f} GiB/卡", flush=True)
        print(f"整体 MFU ≈ "
              f"{6 * n_params * done_tokens / max(pure_time, 1e-9) / (125e12 * world) * 100:.1f}%",
              flush=True)
    if world > 1:
        dist.destroy_process_group()


# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="2×V100 DDP 训练")
    p.add_argument("--prepare", action="store_true", help="只做数据预处理")
    p.add_argument("--data-path", default="data/corpus.jsonl")
    p.add_argument("--cache", default="cache/tokens.bin")
    p.add_argument("--max-lines", type=int, default=20000, help="0 表示全量 32G")
    p.add_argument("--tokenizer", default="gpt2",
                   help='分词器："gpt2"（tiktoken）或 HF 模型名/本地路径，如 Qwen/Qwen2.5-0.5B')
    p.add_argument("--loss-chunk", type=int, default=2048,
                   help="分块交叉熵的行数，词表越大越需要它")
    p.add_argument("--tokenize-workers", type=int, default=8)

    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=12)
    p.add_argument("--n-embd", type=int, default=768)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--tie-embeddings", action="store_true",
                   help="共享 token embedding 与 lm_head；32k 方案开启")

    p.add_argument("--per-device-batch-size", type=int, default=24)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--stop-step", type=int, default=0,
                   help="到达该步后存盘退出（0=不启用）。与 --max-steps 分开："
                        "lr 仍按 --max-steps 的余弦曲线走，便于做限时/预算实验和对比")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--keep-last", type=int, default=2,
                   help="只保留最近几个分步 checkpoint（0=全留）")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--resume", default="",
                   help="从 checkpoint 续训：文件路径，或目录（自动取 ckpt_latest.pt）")
    p.add_argument("--gpu-log", default="",
                   help="把 GPU 温度/功耗/利用率每 log_interval 采样一次写入 csv（默认关闭）")
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--compile", action="store_true",
                   help="torch.compile 融合逐元素算子，MFU 约 +10 个点（首步编译需 1-2 分钟）")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if os.path.dirname(os.path.abspath(args.cache)):
        os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
    if args.prepare:
        prepare_tokens(args)
        return 0
    meta_path = args.cache + ".meta.json"
    if os.path.exists(args.cache) and os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path))
        except Exception:
            meta = {}
        want = meta.get("tokenizer")
        if want and want != args.tokenizer:
            print(f"❌ token 缓存是用 {want} 生成的，与 --tokenizer {args.tokenizer} 不一致。\n"
                  f"   要么换 --cache，要么用 --tokenizer {want}，否则 token id 全是错的。",
                  flush=True)
            return 1
    if not os.path.exists(args.cache):
        print(f"找不到 token 缓存 {args.cache}，先跑：\n"
              f"  python {os.path.basename(__file__)} --prepare --max-lines {args.max_lines}",
              flush=True)
        return 1
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

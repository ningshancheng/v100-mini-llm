#!/usr/bin/env python3
"""构建 monkey + FineWeb-Edu-Chinese v2 混合预训练 cache（32k 词表，uint16 裸 token 流）。

设计：
- monkey 5B token + FineWeb 5B token，合计约 10B token；
- 两路按 ~100M token 的块交替写入，保证最后 2% 验证集同时包含两种来源；
- 每条文档结尾追加 tokenizer 的 eos（<|endoftext|>），与此前 tokens_32k.bin 的格式一致；
- FineWeb 使用 scripts/mix_data_utils.py 的清洗/过滤/精确去重；
- 多进程 tokenize，主进程负责 parquet 读取、清洗与写盘，结果按顺序写回。
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mix_data_utils import (FineWebConfig, iter_fineweb_docs, list_complete_parquet,
                            read_monkey_jsonl)

MONKEY = "data/mobvoi_seq_monkey_general_open_corpus.jsonl"
FINE_DIR = "data/chinese-fineweb-edu-v2"
TOKENIZER = "data/tokenizers/zh32k_mix_v1"
OUT = "cache/tokens_mix10b_32k.bin"

_TOK = None
_EOS = None


def _worker_init(tokenizer_path):
    global _TOK, _EOS
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    _EOS = _TOK.eos_token_id


def _encode_batch(texts):
    """一批文档 -> uint16 裸 token 字节串（每篇后加 eos）。"""
    out = []
    for t in texts:
        out.extend(_TOK.encode(t, add_special_tokens=False))
        out.append(_EOS)
    return np.asarray(out, dtype=np.uint16).tobytes()


def _batched(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def _stream_tokens(pool, batches, inflight=32):
    """有界并发：保持顺序，避免把整个语料一次性塞进任务队列。"""
    pending = collections.deque()
    for b in batches:
        pending.append(pool.apply_async(_encode_batch, (b,)))
        if len(pending) >= inflight:
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()


class Source:
    def __init__(self, name, batches, pool, target, chunk_tokens, inflight):
        self.name = name
        self._batches = batches
        self.pool = pool
        self.target = target
        self.chunk_tokens = chunk_tokens
        self.inflight = inflight
        self.tokens = 0
        self.done = False
        self._stream = None
        self._reported = 0

    def _get_stream(self):
        if self._stream is None:
            self._stream = _stream_tokens(self.pool, self._batches, self.inflight)
        return self._stream

    def take(self, limit: int):
        """取最多约 limit token 的数据；若到达最终 target 则精确截断。

        返回 (bytes, tokens)。非最终块允许整批略微超出 limit。
        """
        if self.done or limit <= 0:
            return b"", 0
        buf = []
        got = 0
        stream = self._get_stream()
        while got < limit:
            try:
                data = next(stream)
            except StopIteration:
                self.done = True
                break
            n = len(data) // 2
            # 任何一批都不能让总 token 数超过 target（块边界可能被整批跨过，故不只判断 final）
            if self.tokens + got + n > self.target:
                keep = self.target - self.tokens - got
                if keep > 0:
                    buf.append(data[: keep * 2])
                    got += keep
                break
            buf.append(data)
            got += n
        self.tokens += got
        return b"".join(buf), got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--monkey", default=MONKEY)
    ap.add_argument("--fineweb-dir", default=FINE_DIR)
    ap.add_argument("--monkey-tokens", type=int, default=5_000_000_000)
    ap.add_argument("--fineweb-tokens", type=int, default=5_000_000_000)
    ap.add_argument("--chunk-tokens", type=int, default=100_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch-docs", type=int, default=1000)
    ap.add_argument("--inflight", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.out) and os.path.getsize(args.out) > 0 and not args.force:
        raise SystemExit(f"输出已存在：{args.out}（加 --force 覆盖）")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.time()
    files = list_complete_parquet(args.fineweb_dir)
    print(f"[init] FineWeb 可用 shard: {len(files)}", flush=True)
    if not files:
        raise SystemExit("没有可用的 FineWeb shard")
    cfg = FineWebConfig()
    fw_stats = {}
    seen = set()
    monkey_count = [0]
    fw_gen = iter_fineweb_docs(files, cfg, batch_size=1000, stats=fw_stats, seen=seen)

    def monkey_gen():
        for t in read_monkey_jsonl(args.monkey):
            monkey_count[0] += 1
            yield t

    monkey_batches = _batched(monkey_gen(), args.batch_docs)
    fineweb_batches = _batched(fw_gen, args.batch_docs)

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(args.workers, initializer=_worker_init, initargs=(args.tokenizer,))
    monkey = Source("monkey", monkey_batches, pool, args.monkey_tokens,
                    args.chunk_tokens, args.inflight)
    fineweb = Source("fineweb", fineweb_batches, pool, args.fineweb_tokens,
                     args.chunk_tokens, args.inflight)

    progress_path = args.out + ".progress.json"
    total = 0
    round_no = 0
    t_start = time.time()
    try:
        with open(args.out, "wb") as f:
            while monkey.tokens < monkey.target or fineweb.tokens < fineweb.target:
                for src in (monkey, fineweb):
                    remain = src.target - src.tokens
                    if remain <= 0:
                        continue
                    limit = min(src.chunk_tokens, remain)
                    if os.environ.get("MIX_DEBUG"):
                        print(f"[debug] {src.name} before={src.tokens:,} remain={remain:,} limit={limit:,} "
                              f"final={limit >= remain}", flush=True)
                    data, n = src.take(limit)
                    if os.environ.get("MIX_DEBUG"):
                        print(f"[debug] {src.name} got={n:,} after={src.tokens:,} done={src.done}", flush=True)
                    if n:
                        f.write(data)
                        total += n
                round_no += 1
                elapsed = time.time() - t_start
                speed = total / max(elapsed, 1)
                progress = {
                    "out": args.out, "total_tokens": total,
                    "monkey_tokens": monkey.tokens, "fineweb_tokens": fineweb.tokens,
                    "monkey_target": monkey.target, "fineweb_target": fineweb.target,
                    "round": round_no, "elapsed_s": round(elapsed, 1),
                    "tok_per_s": int(speed),
                    "fineweb_shards_used": len(fw_stats.get("shards_used", [])),
                    "fineweb_docs_kept": fw_stats.get("docs_kept", 0),
                    "monkey_docs": monkey_count[0],
                    "done": False,
                }
                tmp = progress_path + ".tmp"
                json.dump(progress, open(tmp, "w"), ensure_ascii=False, indent=2)
                os.replace(tmp, progress_path)
                print(f"[mix] {total/1e9:.3f}B/{(monkey.target+fineweb.target)/1e9:.1f}B | "
                      f"monkey {monkey.tokens/1e9:.3f}B | fineweb {fineweb.tokens/1e9:.3f}B | "
                      f"{speed/1000:.0f}k tok/s | shards={len(fw_stats.get('shards_used', []))}", flush=True)
                f.flush()
                if monkey.done and monkey.tokens < monkey.target:
                    print(f"⚠️ monkey 语料耗尽：{monkey.tokens:,} < {monkey.target:,}", flush=True)
                if fineweb.done and fineweb.tokens < fineweb.target:
                    print(f"⚠️ FineWeb 语料耗尽：{fineweb.tokens:,} < {fineweb.target:,}；"
                          f"已用 shard={len(fw_stats.get('shards_used', []))}，请等更多 shard 下载后重跑", flush=True)
                    break
    finally:
        pool.terminate()
        pool.join()

    if monkey.tokens < monkey.target or fineweb.tokens < fineweb.target:
        raise SystemExit(f"未达到目标：monkey={monkey.tokens:,}/{monkey.target:,}, "
                         f"fineweb={fineweb.tokens:,}/{fineweb.target:,}")

    nbytes = os.path.getsize(args.out)
    meta = {
        "tokens": total,
        "dtype": "uint16",
        "format": "bin",
        "vocab_size": 32000,
        "tokenizer": args.tokenizer,
        "lines": monkey_count[0],
        "bytes": nbytes,
        "seconds": round(time.time() - t0, 1),
        "sources": {
            "monkey": {"path": args.monkey, "target_tokens": monkey.target,
                       "tokens": monkey.tokens, "docs": monkey_count[0]},
            "fineweb": {"dir": args.fineweb_dir, "target_tokens": fineweb.target,
                        "tokens": fineweb.tokens, "docs_kept": fw_stats.get("docs_kept", 0),
                        "docs_seen": fw_stats.get("docs_seen", 0),
                        "filter": fw_stats.get("filter", {}),
                        "source_seen": fw_stats.get("source_seen", {}),
                        "source_kept": fw_stats.get("source_kept", {}),
                        "shards_used": [os.path.basename(x) for x in fw_stats.get("shards_used", [])],
                        "bad_shards": [os.path.basename(str(x)) for x in fw_stats.get("bad_shards", [])]},
        },
        "chunk_tokens": args.chunk_tokens,
        "config": cfg.to_dict(),
        "eos": "tokenizer.eos_token_id",
    }
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    progress_path2 = progress_path
    if os.path.exists(progress_path2):
        prog = json.load(open(progress_path2))
        prog["done"] = True
        json.dump(prog, open(progress_path2, "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: meta[k] for k in ("tokens", "bytes", "seconds", "sources")},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"[done] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""训练 monkey + FineWeb 混合语料的 32k 中文 BPE tokenizer：zh32k_mix_v1。

- monkey：从头读 100MB 训练样本；
- FineWeb：从已下载完成的 parquet 分片各抽若干文档，清洗过滤后凑 100MB；
- 用 200MB 混合样本训练 32k BPE，保留 <|endoftext|> / <|im_start|> / <|im_end|> 与 chat template；
- 在 monkey 和 FineWeb 的留出样本上对比旧 zh32k_final 与新 tokenizer 的 tokens/char。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mix_data_utils import (FineWebConfig, accept_fineweb, iter_fineweb_docs,
                            list_complete_parquet, read_monkey_jsonl)

MONKEY = "data/mobvoi_seq_monkey_general_open_corpus.jsonl"
FINE_DIR = "data/chinese-fineweb-edu-v2"
OLD_TOK = "data/tokenizers/zh32k_final"
OUT = "data/tokenizers/zh32k_mix_v1"


def build_monkey_sample(monkey_path: str, target_chars: int, holdout_chars: int):
    train, hold = [], []
    n = 0
    for t in read_monkey_jsonl(monkey_path):
        if n < target_chars:
            train.append(t)
            n += len(t)
        elif len(hold) < 200 and sum(map(len, hold)) < holdout_chars:
            hold.append(t)
        else:
            break
    return train, hold


def build_fineweb_sample(paths, cfg: FineWebConfig, target_chars: int,
                         shard_chars: int = 12 * 1024 * 1024,
                         holdout_shards: int = 2):
    """从每个 shard 头部抽最多 shard_chars 字符，凑 target_chars；最后 holdout_shards 个分片留作留出集。"""
    train_paths = paths[:-holdout_shards] if len(paths) > holdout_shards else paths
    hold_paths = paths[-holdout_shards:] if len(paths) > holdout_shards else []
    train, hold = [], []
    n = 0
    for path in train_paths:
        if n >= target_chars:
            break
        got = 0
        docs = iter_fineweb_docs([path], cfg, stats={})
        for t in docs:
            train.append(t)
            n += len(t)
            got += len(t)
            if n >= target_chars or got >= shard_chars:
                break
    if hold_paths:
        m = 0
        docs = iter_fineweb_docs(hold_paths, cfg, stats={})
        for t in docs:
            hold.append(t)
            m += len(t)
            if m >= 10 * 1024 * 1024:
                break
    return train, hold


def encode_ratio(tok, texts, max_docs=200):
    chars = 0
    toks = 0
    for t in texts[:max_docs]:
        chars += len(t)
        toks += len(tok.encode(t, add_special_tokens=False))
    return {"chars": chars, "tokens": toks,
            "tokens_per_char": round(toks / max(chars, 1), 4),
            "chars_per_token": round(chars / max(toks, 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--monkey", default=MONKEY)
    ap.add_argument("--fineweb-dir", default=FINE_DIR)
    ap.add_argument("--old-tokenizer", default=OLD_TOK,
                    help="用于对比压缩率的旧 tokenizer；不存在则跳过对比")
    ap.add_argument("--monkey-chars", type=int, default=100 * 1024 * 1024)
    ap.add_argument("--fineweb-chars", type=int, default=100 * 1024 * 1024)
    ap.add_argument("--vocab-size", type=int, default=32000)
    args = ap.parse_args()

    t0 = time.time()
    cfg = FineWebConfig()
    files = list_complete_parquet(args.fineweb_dir)
    print(f"[sample] 可用 FineWeb shard: {len(files)}", flush=True)
    if not files:
        raise SystemExit("没有可用的 FineWeb shard")
    print("[sample] 读取 monkey 100MB ...", flush=True)
    monkey_train, monkey_hold = build_monkey_sample(args.monkey, args.monkey_chars, 10 * 1024 * 1024)
    print(f"[sample] monkey train={sum(map(len, monkey_train))/2**20:.1f}MB, hold={len(monkey_hold)} 篇", flush=True)
    print("[sample] 读取 FineWeb 100MB ...", flush=True)
    fw_train, fw_hold = build_fineweb_sample(files, cfg, args.fineweb_chars)
    print(f"[sample] FineWeb train={sum(map(len, fw_train))/2**20:.1f}MB ({len(fw_train)} 篇), "
          f"hold={sum(map(len, fw_hold))/2**20:.1f}MB ({len(fw_hold)} 篇)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    train_texts = monkey_train + fw_train
    print(f"[sample] 合计训练样本 {sum(map(len, train_texts))/2**20:.1f}MB，开始训练 BPE ...", flush=True)

    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, AutoTokenizer

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=args.vocab_size, min_frequency=2,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    t1 = time.time()
    tok.train_from_iterator(train_texts, trainer=tr)
    print(f"[train] BPE 训练完成 {time.time()-t1:.1f}s，vocab={tok.get_vocab_size()}", flush=True)
    tok.save(os.path.join(args.out, "tokenizer.json"))
    ft = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    ft.save_pretrained(args.out)
    tpl = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
           "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")
    cfg_path = os.path.join(args.out, "tokenizer_config.json")
    cfg_json = json.load(open(cfg_path))
    cfg_json["chat_template"] = tpl
    json.dump(cfg_json, open(cfg_path, "w"), ensure_ascii=False, indent=2)

    new_tok = AutoTokenizer.from_pretrained(args.out, local_files_only=True)
    old_tok = None
    if os.path.isdir(args.old_tokenizer):
        old_tok = AutoTokenizer.from_pretrained(args.old_tokenizer, local_files_only=True)
    print("[verify] len", len(new_tok), "eos", new_tok.eos_token_id,
          "im_start", new_tok.convert_tokens_to_ids("<|im_start|>"),
          "im_end", new_tok.convert_tokens_to_ids("<|im_end|>"), flush=True)
    print(new_tok.apply_chat_template([{"role": "user", "content": "你好"}],
                                      tokenize=False, add_generation_prompt=True), flush=True)

    report = {
        "out": args.out, "vocab_size": args.vocab_size,
        "monkey_train_mb": round(sum(map(len, monkey_train)) / 2**20, 1),
        "fineweb_train_mb": round(sum(map(len, fw_train)) / 2**20, 1),
        "fineweb_shards_available": len(files),
        "fineweb_train_docs": len(fw_train),
        "fineweb_first_shard": os.path.basename(files[0]),
        "fineweb_last_shards": [os.path.basename(f) for f in files[-2:]],
        "monkey_holdout": encode_ratio(new_tok, monkey_hold),
        "monkey_holdout_old": encode_ratio(old_tok, monkey_hold) if old_tok else None,
        "fineweb_holdout": encode_ratio(new_tok, fw_hold),
        "fineweb_holdout_old": encode_ratio(old_tok, fw_hold) if old_tok else None,
        "seconds": round(time.time() - t0, 1),
        "config": cfg.to_dict(),
    }
    with open(os.path.join(args.out, "train_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""SFT 效果评测：固定题集 × 多模型 → 自动指标 + 人工打分表。

用法（仓库根目录，需要 GPU）：
    # 单模型
    python scripts/eval_sft.py --ckpt "SFT=checkpoints_sft/sft_latest.pt"

    # 多模型对比（推荐：SFT / 基座 一起跑）
    python scripts/eval_sft.py \
        --ckpt "16L-SFT-v3=checkpoints_sft/sft_latest.pt" \
        --ckpt "16L-base=checkpoints_pretrain/ckpt_step305000.pt"

产物（默认写到 runs/sft_eval_<时间>/）：
    outputs.csv     每条输出的原始文本 + 自动指标（人工打分用这个）
    report.md       自动指标汇总表（按模型 / 按类别）
    scoring.csv     人工评分表模板（空分；填分/盲评统计见 scripts/score_sft.py）

自动指标（不替代人工，只做筛选）：
    rep4      字符 4-gram 重复率 = 1 - 不同4-gram数/总数，越高越像复读机
    echo      输出里是否复读了用户的提问（chat 模式）
    stop_hit  是否正常生成到 <|im_end|> 结束（而不是撞到 max_tokens）
    chars     输出字数
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
_CWD = os.getcwd()
sys.path.insert(0, SRC)

import train_gpt_ddp as T  # noqa: E402

STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
def load_model(path: str, dev: str):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg = T.GPTConfig(**ck["config"])
    model = T.GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(dev, dtype=torch.float16).eval()
    spec = T.checkpoint_tokenizer(ck)
    kind, tok = T.load_tokenizer(spec)
    if kind != "hf":
        raise SystemExit(
            f"eval_sft 需要 HF chat tokenizer（如 Qwen2.5-0.5B）做对话模板；"
            f"当前 checkpoint 的 tokenizer={spec!r} 是 tiktoken/GPT-2，不支持该评测。")
    step = ck.get("step")
    del ck
    stop_ids = set()
    for s in STOP_TOKENS:
        try:
            i = tok.convert_tokens_to_ids(s)
            if i is not None and i >= 0:
                stop_ids.add(i)
        except Exception:
            pass
    return model, cfg, tok, kind, step, stop_ids


def apply_penalty(lg, cur, stop_ids, penalty, window, prompt_len=0, scope="all"):
    """对"已经出现过的 token"压低 logits（CTRL 式）。

    scope="all": 包括 prompt 里的 token（经典实现，但会让模型不敢复述用户给的人名/关键词）
    scope="gen": 只惩罚本次生成出来的 token（对话场景更合理）
    """
    if penalty is None or penalty <= 1.0:
        return
    start = -window if scope == "all" else max(prompt_len, cur.size(1) - window)
    seg = cur[0, start:] if scope == "all" else cur[0, start:]
    ids = torch.unique(seg)
    if stop_ids:
        mask = torch.isin(ids, torch.tensor(sorted(stop_ids), device=ids.device))
        ids = ids[~mask]
    if ids.numel() == 0:
        return
    v = lg[ids]
    lg[ids] = torch.where(v > 0, v / penalty, v * penalty)


def build_ids(tok, kind, item, cfg):
    if item["kind"] == "chat":
        text = tok.apply_chat_template(item["messages"], tokenize=False,
                                       add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False).input_ids
    else:
        ids = tok(item["prompt"], add_special_tokens=False).input_ids
    return ids[-cfg.block_size + 64:]


@torch.no_grad()
def generate(model, cfg, tok, kind, item, dev, max_tokens, temp, top_k, seed,
             penalty=1.0, penalty_window=128, eos_bias=0.0,
             penalty_scope="all"):
    ids = build_ids(tok, kind, item, cfg)
    if not ids:
        ids = [0]
    cur = torch.tensor([ids], device=dev, dtype=torch.long)
    g = torch.Generator(device="cpu").manual_seed(seed)
    n, stop_hit = 0, False
    t0 = time.perf_counter()
    for _ in range(max_tokens):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _ = model(cur[:, -cfg.block_size:])
        lg = logits[0, -1].float() / max(temp, 1e-5)
        stop_ids = getattr(model, "_stop_ids", set())
        apply_penalty(lg, cur, stop_ids, penalty, penalty_window,
                      prompt_len=len(ids), scope=penalty_scope)
        if eos_bias and stop_ids:
            for sid in stop_ids:
                lg[sid] += eos_bias
        if top_k and top_k > 0:
            v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
            lg[lg < v[-1]] = -float("inf")
        nxt = int(torch.multinomial(F.softmax(lg, dim=-1).cpu(), 1, generator=g))
        tid = nxt
        if tid in (model._stop_ids if hasattr(model, "_stop_ids") else set()):
            stop_hit = True
            break
        n += 1
        cur = torch.cat([cur, torch.tensor([[tid]], device=dev)], dim=1)
    secs = time.perf_counter() - t0
    out_ids = cur[0, len(ids):].tolist()
    text = tok.decode(out_ids, skip_special_tokens=True)
    return text, n, stop_hit, secs


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def rep4(text: str) -> float:
    """字符 4-gram 重复率，越高越像复读机。"""
    t = "".join(text.split())
    if len(t) < 8:
        return 0.0
    grams = [t[i:i + 4] for i in range(len(t) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def echoes_prompt(text: str, item) -> bool:
    if item["kind"] == "continue":
        p = item["prompt"]
        return len(p) >= 4 and text[:max(6, len(p) // 2)] == p[:max(6, len(p) // 2)]
    user = [m["content"] for m in item["messages"] if m["role"] == "user"][-1]
    if len(user) < 6:
        return False
    return user[:12] in text


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[],
                    help="模型，格式 名称=路径，可重复")
    ap.add_argument("--prompts", default="scripts/sft_eval_prompts.jsonl")
    ap.add_argument("--out", default="", help="输出目录（默认 runs/sft_eval_<时间>）")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--samples", type=int, default=1, help="每个 prompt 采样几次")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--penalty", type=float, default=1.0,
                    help="重复惩罚（1.0=关闭，建议 1.05~1.15）")
    ap.add_argument("--penalty-window", type=int, default=128,
                    help="惩罚作用的回看窗口（token 数）")
    ap.add_argument("--eos-bias", type=float, default=0.0,
                    help="结束 token 的 logit 偏置（建议 1~2）")
    ap.add_argument("--penalty-scope", choices=["all", "gen"], default="all",
                    help="惩罚范围：all=含 prompt，gen=只罚生成出的 token（对话更合理）")
    args = ap.parse_args()

    if not args.ckpt:
        args.ckpt = ["SFT=checkpoints_sft/sft_latest.pt"]
    models = []
    for spec in args.ckpt:
        name, _, path = spec.partition("=")
        if not os.path.isabs(path):
            path = os.path.join(_CWD, path)
        if not os.path.exists(path):
            print(f"❌ 找不到 {path}")
            return 1
        models.append((name or os.path.basename(path), path))

    pf = args.prompts
    if not os.path.isabs(pf):
        pf = os.path.join(_CWD, pf)
    prompts = [json.loads(l) for l in open(pf, encoding="utf-8") if l.strip()]
    if args.limit:
        prompts = prompts[:args.limit]
    out_dir = args.out or os.path.join("runs", f"sft_eval_{time.strftime('%m%d_%H%M')}")
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(_CWD, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    dev = "cuda"
    rows = []
    for name, path in models:
        print(f"\n>>> 加载 {name}: {path}")
        model, cfg, tok, kind, step, stop_ids = load_model(path, dev)
        model._stop_ids = stop_ids
        print(f"    step={step} params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
              f"stop_ids={sorted(stop_ids)}")
        for item in prompts:
            for s in range(args.samples):
                text, n, stop_hit, secs = generate(
                    model, cfg, tok, kind, item, dev,
                    args.max_tokens, args.temp, args.top_k, args.seed + s,
                    penalty=args.penalty, penalty_window=args.penalty_window,
                    eos_bias=args.eos_bias, penalty_scope=args.penalty_scope)
                rows.append({
                    "model": name, "id": item["id"], "category": item["category"],
                    "kind": item["kind"],
                    "prompt": (item.get("prompt") or item["messages"][-1]["content"]),
                    "output": text.replace("\n", "\\n"),
                    "chars": len(text), "tokens": n,
                    "stop_hit": int(stop_hit), "rep4": round(rep4(text), 3),
                    "echo": int(echoes_prompt(text, item)),
                    "secs": round(secs, 2), "tps": round(n / secs, 1) if secs else 0,
                })
            print(f"    {item['id']:<10} done", flush=True)
        del model, tok
        torch.cuda.empty_cache()

    # ---- 写原始输出 ----
    csv_path = os.path.join(out_dir, "outputs.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n原始输出: {csv_path}")

    # ---- 人工打分校验表 ----
    score_path = os.path.join(out_dir, "scoring.csv")
    with open(score_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "prompt", "model", "output",
                    "score_relevance_1-5", "score_fluency_1-5",
                    "score_correctness_1-5", "score_format_1-5", "comment"])
        for r in rows:
            w.writerow([r["id"], r["category"], r["prompt"], r["model"], r["output"],
                        "", "", "", "", ""])
    print(f"人工评分表: {score_path}")

    # ---- 汇总 ----
    def agg(rs):
        n = len(rs)
        return {
            "n": n,
            "chars": sum(r["chars"] for r in rs) / n,
            "rep4": sum(r["rep4"] for r in rs) / n,
            "echo%": 100 * sum(r["echo"] for r in rs) / n,
            "stop%": 100 * sum(r["stop_hit"] for r in rs) / n,
            "tps": sum(r["tps"] for r in rs) / n,
        }

    lines = ["# SFT 评测报告", "",
             f"- 时间：{time.strftime('%Y-%m-%d %H:%M')}",
             f"- 题集：{args.prompts}（{len(prompts)} 条，每模型采样 {args.samples} 次）",
             f"- 采样：temp={args.temp}, top_k={args.top_k}, max_tokens={args.max_tokens}",
             "", "## 总体", "",
             "| 模型 | n | 平均字数 | 复读率 rep4 | 复读提问% | 正常结束% | tok/s |",
             "|---|---|---|---|---|---|---|"]
    for name, _ in models:
        a = agg([r for r in rows if r["model"] == name])
        lines.append(f"| {name} | {a['n']} | {a['chars']:.0f} | {a['rep4']:.3f} | "
                     f"{a['echo%']:.0f}% | {a['stop%']:.0f}% | {a['tps']:.0f} |")

    cats = sorted({r["category"] for r in rows})
    lines += ["", "## 分类（复读率 rep4 / 正常结束%）", "",
              "| 类别 | " + " | ".join(n for n, _ in models) + " |",
              "|---|" + "---|" * len(models)]
    for c in cats:
        cells = []
        for name, _ in models:
            a = agg([r for r in rows if r["model"] == name and r["category"] == c])
            cells.append(f"{a['rep4']:.3f} / {a['stop%']:.0f}%")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")

    lines += ["", "## 自动指标的局限", "",
              "- rep4 / stop% / echo 只能筛掉明显退化（复读、不复读、不结束），**判断相关性/正确性必须人工打分**；",
              "- 每条输出都在 `outputs.csv`，按 `scoring.csv` 的 4 个维度打 1~5 分，",
              "  4 个维度：相关性、流畅度、正确性、格式（是否按要求的格式回答）。", ""]
    md_path = os.path.join(out_dir, "report.md")
    open(md_path, "w", encoding="utf-8").write("\n".join(lines))
    print(f"报告: {md_path}\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

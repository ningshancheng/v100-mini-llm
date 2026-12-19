#!/usr/bin/env python3
"""把本地全量 sft_t2t_mini 与外部中文 SFT 数据统一成 conversations JSONL，
按固定哈希切出代表性验证集，并输出来源/过滤审计。

用法（仓库根目录；原始数据不随仓库分发）：
    python scripts/build_sft_v3_mix.py \
        --local data/sft_t2t_mini.jsonl \
        --external-dir data/external_sft \
        --out-dir data/sft_mix

输出：
  data/sft_mix/train.jsonl
  data/sft_mix/val.jsonl
  data/sft_mix/meta.json

后面再交给 train_gpt_sft.py --prepare 做 Qwen chat 模板 tokenize；
此处只做来源转换、角色清洗、去重与 val 切分。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import zlib
from collections import Counter, defaultdict

import pyarrow.parquet as pq

SFT_MOD = 250  # 约 0.4% 进 val，按来源均匀抽


def subst(msg):
    if isinstance(msg, str):
        return msg.strip()
    if isinstance(msg, list):
        return "\n".join(x for x in (subst(v) for v in msg) if x)
    return ""


def normalize_messages(msgs):
    if not isinstance(msgs, list):
        return None
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = subst(m.get("content") or "")
        if role not in ("system", "user", "assistant") or not content:
            continue
        out.append({"role": role, "content": content})
    roles = [m["role"] for m in out]
    if "assistant" not in roles or "user" not in roles:
        return None
    return out


def conv(user, assistant, system=None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": assistant})
    return normalize_messages(msgs)


def map_io(d):
    instruction = subst(d.get("instruction") or d.get("inputs") or d.get("input") or "")
    inp = subst(d.get("input") or "")
    output = subst(d.get("output") or d.get("targets") or "")
    # CodeFeedback 只有 input/output，没有 instruction
    if not instruction:
        instruction = inp
        inp = ""
    if not instruction or not output:
        return None
    user = instruction + ("\n\n" + inp if inp else "")
    return conv(user, output)


def map_exam(d):
    parts = [subst(d.get(k) or "") for k in ("textbox_q_instruction", "textbox_q_context", "textbox_question")]
    user = "\n\n".join(x for x in parts if x)
    answer = subst(d.get("textbox_answer") or "")
    analysis = subst(d.get("textbox_answer_analysis") or "")
    if not user or not answer:
        return None
    if analysis:
        answer += "\n\n解析：" + analysis
    return conv(user, answer)


def map_refgpt(d):
    text = subst(d.get("dialogue") or "")
    if not text:
        return None
    parts = re.split(r"<\s*(user|assistant)\s*>", text)
    msgs = []
    i = 1
    while i + 1 < len(parts):
        role = parts[i].strip().lower()
        content = parts[i + 1].strip()
        if role in ("user", "assistant") and content:
            msgs.append({"role": role, "content": content})
        i += 2
    return normalize_messages(msgs)


def map_ccmc(d):
    """CCMC：每条含 round_0..round_4，每轮 prompt + response；
    response 是 JSON 字符串，含 Q/A。抽成多轮 Q/A 对话。"""
    msgs = []
    for k in ("round_0", "round_1", "round_2", "round_3", "round_4"):
        r = d.get(k)
        if not isinstance(r, dict):
            continue
        resp = r.get("response")
        obj = None
        if isinstance(resp, str):
            txt = resp.strip()
            try:
                obj = json.loads(txt)
            except Exception:
                try:
                    import ast
                    obj = ast.literal_eval(txt)
                except Exception:
                    obj = None
        elif isinstance(resp, dict):
            obj = resp
        if isinstance(obj, dict):
            q = subst(obj.get("Q") or obj.get("q") or "")
            a = subst(obj.get("A") or obj.get("a") or "")
            if q and a:
                msgs.append({"role": "user", "content": q})
                msgs.append({"role": "assistant", "content": a})
    return normalize_messages(msgs) if msgs else None


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                yield None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default="data/sft_t2t_mini.jsonl",
                    help="本地全量 SFT JSONL")
    ap.add_argument("--external-dir", default="data/external_sft",
                    help="外部数据根目录（COIG / aya / RefGPT-Fact / CodeFeedback-zh）")
    ap.add_argument("--out-dir", default="data/sft_mix")
    ap.add_argument("--val-mod", type=int, default=SFT_MOD)
    ap.add_argument("--ccmc", default="", help="CCMC 解压后的 json/jsonl 路径；空则自动找")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")
    seen = set()
    stats = defaultdict(lambda: {"seen": 0, "kept": 0, "dropped": 0, "train": 0, "val": 0, "dedup": 0})
    dropped_reason = Counter()
    train_n = val_n = 0

    with open(train_path, "w", encoding="utf-8") as ft, open(val_path, "w", encoding="utf-8") as fv:
        def emit(source, idx, msgs):
            nonlocal train_n, val_n
            s = stats[source]
            s["seen"] += 1
            if msgs is None:
                s["dropped"] += 1
                dropped_reason[source + ":bad_schema"] += 1
                return
            key = hashlib.blake2b(
                json.dumps(msgs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                digest_size=16,
            ).digest()
            if key in seen:
                s["dedup"] += 1
                return
            seen.add(key)
            s["kept"] += 1
            is_val = (zlib.crc32(f"{source}:{idx}".encode()) % args.val_mod == 0)
            rec = {"conversations": msgs, "source": source}
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            if is_val:
                fv.write(line)
                val_n += 1
                s["val"] += 1
            else:
                ft.write(line)
                train_n += 1
                s["train"] += 1

        # 1) 本地全量
        for i, d in enumerate(iter_jsonl(args.local)):
            if d is None:
                stats["local"]["seen"] += 1
                stats["local"]["dropped"] += 1
                dropped_reason["local:bad_json"] += 1
                continue
            emit("local", i, normalize_messages(d.get("conversations") or d.get("messages")))

        # 2) COIG exam / human value parts / leetcode / CCMC
        for name, path, mapper in [
            ("coig_exam", f"{args.external_dir}/COIG/exam_instructions.jsonl", map_exam),
            ("coig_value", f"{args.external_dir}/COIG/human_value_alignment_instructions_part1.json", map_io),
            ("coig_value2", f"{args.external_dir}/COIG/human_value_alignment_instructions_part2.json", None),
            ("coig_leetcode", f"{args.external_dir}/COIG/leetcode_instructions.jsonl", map_io),
        ]:
            if not os.path.exists(path):
                print("SKIP missing", path)
                continue
            if path.endswith(".json"):
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                except json.JSONDecodeError:
                    # 例如 human_value_alignment_instructions_part2.json 实际是 JSONL
                    data = iter_jsonl(path)
            else:
                data = iter_jsonl(path)
            for i, d in enumerate(data):
                if d is None:
                    stats[name]["seen"] += 1; stats[name]["dropped"] += 1
                    dropped_reason[name + ":bad_json"] += 1
                    continue
                msgs = mapper(d) if mapper else (map_exam(d) or map_io(d))
                emit(name, i, msgs)

        # CCMC 解压目录
        ccmc_paths = []
        if args.ccmc:
            ccmc_paths = [args.ccmc]
        else:
            ccmc_dir = f"{args.external_dir}/COIG/ccmc"
            ccmc_paths = sorted(glob.glob(ccmc_dir + "/**/*.json", recursive=True) + glob.glob(ccmc_dir + "/**/*.jsonl", recursive=True))
        ccmc_i = 0
        for p in ccmc_paths:
            if not os.path.exists(p):
                continue
            if p.endswith(".jsonl"):
                records = iter_jsonl(p)
            else:
                with open(p, encoding="utf-8") as f:
                    obj = json.load(f)
                records = obj if isinstance(obj, list) else [obj]
            for d in records:
                emit("coig_ccmc", ccmc_i, map_ccmc(d) if isinstance(d, dict) else None)
                ccmc_i += 1

        # 3) Aya 中文
        aya = f"{args.external_dir}/aya/train.parquet"
        if os.path.exists(aya):
            t = pq.read_table(aya)
            d = t.to_pydict()
            for i in range(t.num_rows):
                if d.get("language_code", [None] * t.num_rows)[i] != "zho":
                    continue
                emit("aya_zh", i, conv(subst(d["inputs"][i]), subst(d["targets"][i])))

        # 4) RefGPT-Fact 中文
        rg = f"{args.external_dir}/RefGPT-Fact/zh.parquet"
        if os.path.exists(rg):
            t = pq.read_table(rg)
            d = t.to_pydict()
            for i in range(t.num_rows):
                emit("refgpt_zh", i, map_refgpt(
                    {"dialogue": d.get("dialogue", [""] * t.num_rows)[i]}))
        else:
            print("SKIP missing", rg)

        # 5) CodeFeedback 中文
        cf = f"{args.external_dir}/CodeFeedback-zh/CodeFeedback-Filtered-Instruction-Chinese.jsonl"
        if os.path.exists(cf):
            for i, d in enumerate(iter_jsonl(cf)):
                emit("codefeedback_zh", i, map_io(d) if d is not None else None)
        else:
            print("SKIP missing", cf)

    meta = {
        "sources": {k: dict(v) for k, v in stats.items()},
        "dropped_reason": dict(dropped_reason),
        "train": train_n, "val": val_n, "samples": train_n + val_n,
        "val_mod": args.val_mod,
        "excluded": ["COIG translated_instructions.jsonl（抽查为英文，不混入中文主集）"],
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    # 简单的合并文件，val 放末尾，供 train_gpt_sft.py --prepare 使用
    mix_path = os.path.join(args.out_dir, "mixed.jsonl")
    with open(mix_path, "wb") as f:
        for p in (train_path, val_path):
            with open(p, "rb") as g:
                while True:
                    b = g.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"wrote {mix_path} ({os.path.getsize(mix_path)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()

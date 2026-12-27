#!/usr/bin/env python3
"""monkey + FineWeb-Edu-Chinese v2 混合预训练数据的清洗/过滤公共工具。

约定：
- monkey 语料保持原样（与此前 16L / 32k 实验一致），只读取 JSONL 的 text 字段；
- FineWeb 语料做轻量规则清洗（Markdown 图片、裸 URL、HTML 标签、控制字符、空白归一），
  再按 score / 长度 / 汉字占比过滤；所有阈值集中在 FineWebConfig，便于复现和调整。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict, field

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
IMG_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
HTML_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"https?://[^\s<>\"'）)]+")
INLINE_WS_RE = re.compile(r"[ \t\f\v]+")
MULTI_NL_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class FineWebConfig:
    """FineWeb 过滤阈值（默认值来自 2026-12-21 抽样质检（见 docs/09-32k-tokenizer-fineweb.md））。"""
    score_min: float = 0.62         # 质检建议 0.62（保量，丢约 13.8%）或 0.65（保质，丢约 31%）
    min_chars: int = 200            # 过短文档（抽样 <200 字约 1.1%）
    max_chars: int = 1_000_000      # 不按长度丢弃（参考分片最长 56 万字），仅挡极端异常
    min_cjk_chars: int = 50         # 至少 50 个汉字
    min_cjk_ratio: float = 0.30     # 汉字占非空白字符比例（抽样约 0.8% 低于 0.3）
    dedup: bool = True              # 文档级精确去重（clean 后全文 blake2b-64）
    # 质检发现 MiChao 图片/URL 问题集中（3.9%），TeleChat 政策模板文偏多（17.9%）；
    # 来源过滤按 clean 后文本 hash 做确定性抽样，保证可复现。
    drop_sources: tuple = ("MiChao",)
    downweight_sources: dict = field(default_factory=lambda: {"TeleChat": 0.5})

    def to_dict(self):
        return asdict(self)


def clean_fineweb_text(text: str) -> str:
    """轻量清洗：去掉图片 Markdown/HTML 标签/裸 URL/控制字符，归一行内空白与多空行。"""
    if not isinstance(text, str):
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = CTRL_RE.sub("", t)
    t = IMG_MD_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = INLINE_WS_RE.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    t = MULTI_NL_RE.sub("\n\n", t)
    return t.strip()


def cjk_stats(text: str):
    """返回 (汉字数, 非空白字符数)。"""
    cjk = len(CJK_RE.findall(text))
    nonspace = len(re.sub(r"\s", "", text))
    return cjk, nonspace


def accept_fineweb(text: str, score: float, cfg: FineWebConfig):
    """按配置判断是否保留；返回 (clean_text, reason)，reason 为 None 表示保留。"""
    if not isinstance(text, str) or not text.strip():
        return "", "empty"
    if score is not None and score < cfg.score_min:
        return "", "low_score"
    t = clean_fineweb_text(text)
    n = len(t)
    if n < cfg.min_chars:
        return "", "short"
    if n > cfg.max_chars:
        return "", "long"
    cjk, nonspace = cjk_stats(t)
    if cjk < cfg.min_cjk_chars:
        return "", "low_cjk"
    if nonspace and cjk / nonspace < cfg.min_cjk_ratio:
        return "", "low_cjk_ratio"
    return t, None


def doc_hash(text: str) -> int:
    """64 bit 文档哈希，用于精确去重。"""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def read_monkey_jsonl(path: str):
    """流式读取 monkey JSONL，产出 text（保持原样）。"""
    import json
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line).get("text", "")
            except Exception:
                continue
            if t:
                yield t


def iter_fineweb_docs(paths, cfg: FineWebConfig, batch_size: int = 1000,
                      stats: dict | None = None, seen: set | None = None):
    """流式读取若干 FineWeb parquet，清洗过滤并精确去重，产出 text。

    paths 中无法读取的 shard（下载中/损坏）会被跳过并记录到 stats["bad_shards"]。
    """
    import pyarrow.parquet as pq

    if stats is None:
        stats = {}
    stats.setdefault("docs_seen", 0)
    stats.setdefault("docs_kept", 0)
    stats.setdefault("filter", {})
    stats.setdefault("bad_shards", [])
    stats.setdefault("shards_used", [])
    stats.setdefault("source_seen", {})
    stats.setdefault("source_kept", {})
    if seen is None:
        seen = set()

    for path in paths:
        try:
            pf = pq.ParquetFile(path)
            n_rg = pf.metadata.num_row_groups
        except Exception:
            stats["bad_shards"].append(str(path))
            continue
        used = False
        for rg in range(n_rg):
            try:
                it = pf.iter_batches(batch_size=batch_size, row_groups=[rg],
                                     columns=["text", "score", "source"])
            except Exception:
                stats["bad_shards"].append(f"{path}#rg{rg}")
                break
            try:
                for batch in it:
                    d = batch.to_pydict()
                    texts = d["text"]
                    scores = d["score"]
                    sources = d["source"]
                    for i in range(len(texts)):
                        stats["docs_seen"] += 1
                        src = sources[i]
                        stats["source_seen"][src] = stats["source_seen"].get(src, 0) + 1
                        t, reason = accept_fineweb(texts[i], scores[i], cfg)
                        if reason is not None:
                            stats["filter"][reason] = stats["filter"].get(reason, 0) + 1
                            continue
                        if src in cfg.drop_sources:
                            stats["filter"]["drop_source"] = stats["filter"].get("drop_source", 0) + 1
                            continue
                        h = None
                        w = cfg.downweight_sources.get(src)
                        if w is not None and w < 1.0:
                            h = doc_hash(t)
                            if (h % 1000) >= int(w * 1000):
                                stats["filter"]["downweight"] = stats["filter"].get("downweight", 0) + 1
                                continue
                        if cfg.dedup:
                            if h is None:
                                h = doc_hash(t)
                            if h in seen:
                                stats["filter"]["dup"] = stats["filter"].get("dup", 0) + 1
                                continue
                            seen.add(h)
                        stats["docs_kept"] += 1
                        stats["source_kept"][src] = stats["source_kept"].get(src, 0) + 1
                        used = True
                        yield t
            except Exception:
                stats["bad_shards"].append(f"{path}#read")
                break
        if used:
            stats["shards_used"].append(str(path))


def list_complete_parquet(fineweb_dir: str, probe: bool = True):
    """列出 FineWeb 目录下的 parquet（跳过 .aria2 与读取失败的文件）。"""
    import glob
    import os

    files = [f for f in glob.glob(os.path.join(fineweb_dir, "*")) if os.path.isfile(f)]
    out = []
    for f in sorted(files):
        if f.endswith(".aria2") or f.endswith(".json") or f.endswith(".txt"):
            continue
        if probe:
            try:
                import pyarrow.parquet as pq
                pq.ParquetFile(f).metadata  # 只读 footer
            except Exception:
                continue
        out.append(f)
    return out

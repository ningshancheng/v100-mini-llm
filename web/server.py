#!/usr/bin/env python3
"""训练好的 GPT 模型的本地 Web 服务（纯标准库，无第三方 Web 依赖）。

启动（仓库根目录）：
    python web/server.py                    # 默认 127.0.0.1:8770
    python web/server.py --port 8888

checkpoint 约定放在仓库根目录的 checkpoints*/ 下（*.pt），id 为相对仓库根的路径。

接口：
    GET  /                    前端页面
    GET  /api/models          列出所有 checkpoint
    GET  /api/status          设备 / 显存 / 当前加载的模型
    POST /api/generate        流式生成（SSE），逐 token 推给前端

设计说明：
* 模型是「基座模型」（只做过 next-token 预训练），不是聊天模型。
  所以这里的交互是「给一段开头，让它续写」，不是问答。
* 只缓存最近用过的 2 个模型，避免把 16 GiB 显存吃满。
* 生成时加锁：同一时刻只有一个请求在跑 GPU，防止互相抢显存。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
STATIC = Path(__file__).resolve().parent / "static"

sys.path.insert(0, str(SRC))
import torch  # noqa: E402

import train_gpt_ddp as T  # noqa: E402

LOCK = threading.Lock()
MODELS: "OrderedDict[tuple[str, str], tuple]" = OrderedDict()
MAX_CACHED = 2


# --------------------------------------------------------------------------
# 模型管理
# --------------------------------------------------------------------------
def list_checkpoints() -> list[dict]:
    items = []
    for p in sorted(ROOT.glob("checkpoints*/*.pt")):
        if "_latest" in p.name:
            continue
        m = re.search(r"step(\d+)", p.name)
        items.append({
            "id": str(p.relative_to(ROOT)),
            "name": f"{p.parent.name} / step {m.group(1) if m else '?'}",
            "dir": p.parent.name,
            "step": int(m.group(1)) if m else 0,
            "size_gb": round(p.stat().st_size / 2**30, 2),
            "mtime": int(p.stat().st_mtime),
        })
    items.sort(key=lambda x: (x["dir"], x["step"]), reverse=True)
    return items


def pick_device(pref: str) -> str:
    if pref == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free, _ = torch.cuda.mem_get_info()
    except Exception:
        free = 0
    if pref == "cuda":
        return "cuda"
    # auto：至少留 5 GiB 空闲才上 GPU，避免和正在跑的训练抢显存导致训练 OOM
    return "cuda" if free > 5 * 2**30 else "cpu"


def get_model(path: str, device_pref: str):
    # 只允许加载 list_checkpoints() 列出的本地 checkpoint，拒绝任意路径/.. 穿越
    allowed = {item["id"] for item in list_checkpoints()}
    if path not in allowed:
        raise ValueError(f"未知模型 id：{path}")
    dev = pick_device(device_pref)
    key = (path, dev)
    if key in MODELS:
        MODELS.move_to_end(key)
        return MODELS[key]

    # path 已在上面的白名单中，这里只确认文件仍存在；允许 checkpoint 目录是符号链接
    full = ROOT / path
    if not full.is_file():
        raise FileNotFoundError(path)
    ck = torch.load(full, map_location="cpu", mmap=True, weights_only=True)
    cfg = T.GPTConfig(**ck["config"])
    model = T.GPT(cfg)
    model.load_state_dict(ck["model"])
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model.to(dev, dtype=dtype).eval()

    spec = T.checkpoint_tokenizer(ck)
    kind, tok = T.load_tokenizer(spec)
    info = {
        "step": ck.get("step"),
        "params": sum(p.numel() for p in model.parameters()),
        "vocab": cfg.vocab_size,
        "tokenizer": spec,
        "block_size": cfg.block_size,
        "device": dev,
    }
    del ck

    MODELS[key] = (model, kind, tok, info)
    while len(MODELS) > MAX_CACHED:
        MODELS.popitem(last=False)
    return MODELS[key]


# --------------------------------------------------------------------------
# 生成
# --------------------------------------------------------------------------
class IncrementalDecoder:
    """把逐个 token 解码成文本，并且不吐出半个汉字。

    中文字符在 UTF-8 里占 2~3 字节，一个 token 可能只覆盖其中一部分，
    直接解码末尾会出现 �。这里先把末尾的替换字符剪掉，等下一个 token 补齐。
    """

    def __init__(self, kind: str, tok, ids: list[int]):
        self.kind, self.tok, self.ids = kind, tok, list(ids)
        self.emitted = self._text()

    def _text(self) -> str:
        if self.kind == "tiktoken":
            return self.tok.decode(self.ids)
        return self.tok.decode(self.ids, skip_special_tokens=False)

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        text = self._text()
        while text.endswith("\ufffd"):
            text = text[:-1]
        if len(text) > len(self.emitted) and text.startswith(self.emitted):
            delta = text[len(self.emitted):]
            self.emitted = text
            return delta
        return ""


def make_encode(kind: str, tok):
    if kind == "tiktoken":
        return lambda s: tok.encode(s)
    return lambda s: tok.encode(s, add_special_tokens=False)


def stream_generate(path: str, prompt: str, max_tokens: int, temperature: float,
                    top_k: int, device_pref: str, mode: str = "continue",
                    messages=None, repetition_penalty: float = 1.0,
                    penalty_window: int = 128, eos_bias: float = 0.0,
                    penalty_scope: str = "gen"):
    model, kind, tok, info = get_model(path, device_pref)
    encode = make_encode(kind, tok)
    dev = info["device"]

    stop_id = None
    if mode == "chat":
        if kind != "hf":
            raise ValueError("当前 checkpoint 使用 GPT-2/tiktoken 词表，不支持 chat 模板；请用 continue 模式")
        # 用 Qwen 的对话模板拼 prompt，生成到 <|im_end|> 停
        msgs = messages or [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False).input_ids
        ids = ids[-info["block_size"] + 64:]          # 超长对话只保留尾部
        stop_id = tok.convert_tokens_to_ids("<|im_end|>")
    else:
        ids = encode(prompt)

    if not ids:
        ids = [0]
    n_prompt = len(ids)
    dec = IncrementalDecoder(kind, tok, ids)
    cur = torch.tensor([ids], device=dev, dtype=torch.long)

    yield {"type": "meta", "device": dev, "step": info["step"], "mode": mode,
           "params": info["params"], "tokenizer": info["tokenizer"],
           "block_size": info["block_size"]}

    t0 = time.perf_counter()
    produced = 0
    with torch.no_grad():
        for _ in range(max_tokens):
            with torch.amp.autocast("cuda", dtype=torch.float16,
                                    enabled=(dev == "cuda")):
                logits, _ = model(cur[:, -info["block_size"]:])
            lg = logits[:, -1, :].float() / max(temperature, 1e-5)
            # 重复惩罚：压一压已经出现过的 token，别让它进入复读回路
            if repetition_penalty and repetition_penalty > 1.0:
                gen_cur = cur[0, n_prompt:] if penalty_scope == "gen" else cur[0]
                ids = torch.unique(gen_cur[-penalty_window:])
                if stop_id is not None:
                    ids = ids[ids != stop_id]
                if ids.numel():
                    v = lg[0, ids]
                    lg[0, ids] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
            # 结束 token 偏置：模型太不爱收尾，给它一点推力
            if eos_bias and stop_id is not None:
                lg[0, stop_id] += eos_bias
            if top_k and top_k > 0:
                v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
                lg[lg < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(lg, dim=-1), 1)
            tid = int(nxt.item())
            if stop_id is not None and tid == stop_id:
                break
            delta = dec.push(tid)
            produced += 1
            if delta:
                yield {"type": "token", "text": delta}
            cur = torch.cat([cur, nxt], dim=1)

    secs = time.perf_counter() - t0
    if dev == "cuda":
        torch.cuda.empty_cache()      # 把本轮的临时 block 还回去，别一直占着显存
    yield {"type": "done", "tokens": produced, "secs": round(secs, 2),
           "tps": round(produced / secs, 1) if secs else 0}


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "V100MiniLLM/1.0"

    def log_message(self, fmt, *args):   # 安静一点
        if os.environ.get("WEB_DEBUG"):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/healthz":
            # 仅供网关/监控探活：不加载模型、不暴露 checkpoint 列表
            body = {"ok": True, "models": len(list_checkpoints())}
            return self._send(200, json.dumps(body).encode(), "application/json; charset=utf-8")
        if path == "/api/models":
            return self._send(200, json.dumps(list_checkpoints(), ensure_ascii=False).encode(),
                              "application/json; charset=utf-8")
        if path == "/api/status":
            body = {"cuda": torch.cuda.is_available(), "cached": len(MODELS),
                    "loaded": [{"path": k[0], "device": k[1]} for k in MODELS]}
            if torch.cuda.is_available():
                try:
                    free, total = torch.cuda.mem_get_info()
                    body["gpu_free_gb"] = round(free / 2**30, 2)
                    body["gpu_total_gb"] = round(total / 2**30, 2)
                except Exception:
                    pass
            return self._send(200, json.dumps(body).encode(), "application/json")

        rel = "index.html" if path == "/" else path.lstrip("/")
        f = (STATIC / rel).resolve()
        if not f.is_relative_to(STATIC.resolve()) or not f.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "application/javascript; charset=utf-8",
                 ".svg": "image/svg+xml"}.get(f.suffix, "application/octet-stream")
        return self._send(200, f.read_bytes(), ctype)

    def do_POST(self):
        if not self.path.startswith("/api/generate"):
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._send(400, b'{"error":"bad json"}', "application/json")

        path = req.get("model", "")
        prompt = req.get("prompt", "")
        if not path:
            return self._send(400, b'{"error":"missing model"}', "application/json")
        if path not in {item["id"] for item in list_checkpoints()}:
            return self._send(400, b'{"error":"unknown model"}', "application/json")

        # 限制生成参数，避免超长/异常输入把显存或服务打满
        try:
            max_tokens = max(1, min(int(req.get("max_tokens", 60)), 1024))
            temperature = max(0.05, min(float(req.get("temperature", 0.9)), 2.0))
            top_k = max(0, min(int(req.get("top_k", 50)), 500))
            repetition_penalty = max(1.0, min(float(req.get("repetition_penalty", 1.1)), 2.0))
            eos_bias = max(-10.0, min(float(req.get("eos_bias", 2.0)), 10.0))
        except (TypeError, ValueError):
            return self._send(400, b'{"error":"bad sampling parameters"}', "application/json")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(obj):
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        try:
            with LOCK:   # 同一时刻只让一个请求用 GPU
                for ev in stream_generate(
                        path, prompt, max_tokens, temperature, top_k,
                        req.get("device", "auto"), req.get("mode", "continue"),
                        req.get("messages"),
                        repetition_penalty=repetition_penalty,
                        penalty_window=int(req.get("penalty_window", 128)),
                        eos_bias=eos_bias,
                        penalty_scope=req.get("penalty_scope", "gen")):
                    emit(ev)
        except Exception as e:  # noqa: BLE001
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    args = p.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"模型服务已启动：http://{args.host}:{args.port}")
    print(f"checkpoint 目录：{ROOT}/checkpoints*/")
    print("按 Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()

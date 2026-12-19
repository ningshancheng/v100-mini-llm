#!/usr/bin/env python3
"""GPU 指标采样：一次查询、一次写盘、进程不驻留。

为什么不用 nvtop / 常驻监控循环：
    这台机器上 nvtop 3.0.2 曾在训练中把 NVML 的内核锁卡死（之后 nvidia-smi、
    nvtop、甚至新进程初始化 CUDA 全部挂住）。常驻的 NVML 客户端一旦阻塞，
    锁就不会释放。这里改成「需要时起一个 nvidia-smi 子进程、拿到结果立刻退出」，
    并且带超时——即使 NVML 真的卡住，也只会丢掉这一行采样，不会拖住训练。

用法（被训练脚本调用）：
    import gpu_metrics as G
    G.append("runs/gpu_xxx.csv", step=100)

单独看当前状态：
    python gpu_metrics.py --watch 10          # 每 10 秒打印一行
    python gpu_metrics.py --summary gpu.csv   # 汇总已有的 csv
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import sys
import time

# nvidia-smi 的字段名 与 我们内部的短名 是两套东西，别混用
NVML_FIELDS = ["timestamp", "index", "temperature.gpu", "utilization.gpu",
               "power.draw", "memory.used", "clocks.sm"]
KEYS = ["timestamp", "index", "temp_c", "util_pct", "power_w",
        "mem_used_mib", "clocks_sm_mhz"]
FIELDS = KEYS

_CMD = ["nvidia-smi",
        "--query-gpu=" + ",".join(NVML_FIELDS),
        "--format=csv,noheader,nounits"]


def query(timeout: float = 2.0):
    """返回当前各卡指标；NVML 卡住/超时/命令不存在时返回 []，绝不抛异常。"""
    try:
        out = subprocess.run(_CMD, capture_output=True, text=True,
                             timeout=timeout).stdout
    except Exception:
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(KEYS):
            continue
        try:
            rows.append({
                "timestamp": parts[0],
                "index": int(parts[1]),
                "temp_c": int(parts[2]),
                "util_pct": int(parts[3]),
                "power_w": float(parts[4]),
                "mem_used_mib": int(parts[5]),
                "clocks_sm_mhz": int(parts[6]),
            })
        except ValueError:
            continue
    return rows


def write_rows(path: str, rows, step: int | None = None):
    if not rows:
        return
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step"] + FIELDS)
        for r in rows:
            w.writerow([step if step is not None else ""] + [r[k] for k in FIELDS])


def append(path: str, step: int | None = None):
    """采样一次并追加到 csv；首行写表头。返回本次采到的行。"""
    rows = query()
    if not rows:
        return []
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step"] + FIELDS)
        for r in rows:
            w.writerow([step if step is not None else ""] + [r[k] for k in FIELDS])
    return rows


def summarize(path: str):
    if not os.path.exists(path):
        print(f"没有 {path}")
        return
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print("csv 为空")
        return
    gpus = sorted({r["index"] for r in rows})
    print(f"样本数 {len(rows)}，GPU {', '.join(gpus)}")
    for g in gpus:
        rs = [r for r in rows if r["index"] == g]
        def col(k):
            return [float(r[k]) for r in rs if r[k] not in ("", None)]
        t, u, p, m, c = (col("temp_c"), col("util_pct"), col("power_w"),
                         col("mem_used_mib"), col("clocks_sm_mhz"))
        print(f"\nGPU{g}：")
        for name, v, unit in (("温度", t, "°C"), ("利用率", u, "%"),
                              ("功耗", p, "W"), ("显存", m, "MiB"),
                              ("SM 频率", c, "MHz")):
            if v:
                print(f"  {name:<6} 平均 {sum(v)/len(v):7.1f}{unit}"
                      f"   最高 {max(v):7.1f}{unit}   最低 {min(v):7.1f}{unit}")

    # 后半段是否比前半段慢（热降频的间接证据）
    if len(rows) > 20:
        half = len(rows) // 2
        c1 = [float(r["clocks_sm_mhz"]) for r in rows[:half] if r["clocks_sm_mhz"]]
        c2 = [float(r["clocks_sm_mhz"]) for r in rows[half:] if r["clocks_sm_mhz"]]
        if c1 and c2:
            print(f"\nSM 频率：前半段 {sum(c1)/len(c1):.0f} MHz → "
                  f"后半段 {sum(c2)/len(c2):.0f} MHz")


# ---------------------------------------------------------------------------
# 看板：同一个面板原地刷新（不刷屏），超阈值高亮
# ---------------------------------------------------------------------------
class C:
    """ANSI 颜色；重定向到文件时自动关闭（可用 FORCE_COLOR=1 强制）。"""
    on = (os.environ.get("NO_COLOR") is None
          and (sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"))
    R = "\033[31m" if on else ""
    Y = "\033[33m" if on else ""
    G = "\033[32m" if on else ""
    DIM = "\033[2m" if on else ""
    B = "\033[1m" if on else ""
    X = "\033[0m" if on else ""


SPARK = "▁▂▃▄▅▆▇█"


def spark(values, lo, hi):
    if not values:
        return ""
    span = max(hi - lo, 1e-9)
    out = []
    for v in values:
        k = int((v - lo) / span * (len(SPARK) - 1))
        out.append(SPARK[max(0, min(len(SPARK) - 1, k))])
    return "".join(out)


def colored(text, level):
    """level: 0 正常 / 1 警告 / 2 危险"""
    return (C.R if level >= 2 else C.Y if level == 1 else C.G) + text + C.X


def dashboard(interval: float, out: str, mem_total_mib: int = 16384):
    """单面板原地刷新。所有行数固定，用光标上移覆盖，不产生滚动。"""
    from collections import deque
    hist = {}
    gpu_idx = []
    first = True
    try:
        n_lines = 0
        while True:
            rows = append(out, None) if out else query()
            now = time.strftime("%H:%M:%S")
            lines = []
            lines.append(f"{C.B}GPU 监控{C.X}  {now}  刷新 {interval:g}s  "
                         f"{C.DIM}(Ctrl+C 退出){C.X}")
            lines.append(C.DIM + "─" * 78 + C.X)

            if not rows:
                if gpu_idx:
                    for i in gpu_idx:
                        lines.append(f"GPU{i}  {colored('—（本次无响应）', 2)}")
                else:
                    lines.append(colored("NVML 无响应，等待下次采样…", 2))
            for r in rows:
                i = r["index"]
                if i not in hist:
                    hist[i] = {"temp": deque(maxlen=24), "util": deque(maxlen=24)}
                    gpu_idx.append(i)
                hist[i]["temp"].append(r["temp_c"])
                hist[i]["util"].append(r["util_pct"])

                mem_pct = r["mem_used_mib"] / mem_total_mib * 100
                t_lvl = 2 if r["temp_c"] >= 82 else 1 if r["temp_c"] >= 75 else 0
                u_lvl = 2 if r["util_pct"] < 30 else 1 if r["util_pct"] < 80 else 0
                m_lvl = 2 if mem_pct >= 97 else 1 if mem_pct >= 88 else 0
                p_lvl = 2 if r["power_w"] > 250 else 0

                t = f"{r['temp_c']:>3}°C"
                u = f"{r['util_pct']:>3}%"
                pw = f"{r['power_w']:>6.1f}W"
                mem = f"{r['mem_used_mib']:>5}/{mem_total_mib}MiB"
                lines.append(
                    f"GPU{i}  温度 {colored(t, t_lvl)}  "
                    f"占用 {colored(u, u_lvl)}  "
                    f"功耗 {colored(pw, p_lvl)}  "
                    f"显存 {colored(mem, m_lvl)}  "
                    f"{r['clocks_sm_mhz']:>4}MHz"
                )

            for i in gpu_idx:
                t = list(hist[i]["temp"])
                u = list(hist[i]["util"])
                lines.append(f"{C.DIM}GPU{i} 温度 {spark(t, 40, 90)}  占用 {spark(u, 0, 100)}{C.X}")

            lines.append(C.DIM + "─" * 78 + C.X)
            lines.append(C.DIM + "绿=正常  黄=注意(温度≥75/占用<80%/显存≥88%)  "
                                 "红=危险(温度≥82/占用<30%/显存≥97%)" + C.X)

            if not first:
                while len(lines) < n_lines:      # 保持高度固定，否则光标会错位
                    lines.append("")

            if first:
                sys.stdout.write("\n".join(lines) + "\n")
                first = False
                n_lines = len(lines)
            else:
                sys.stdout.write(f"\033[{n_lines}A")
                sys.stdout.write("\n".join(l + "\033[K" for l in lines) + "\n")
            sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n已停止")
    except BrokenPipeError:
        pass          # 被 head / tee 关闭时安静退出


def _pause_training(pid_file: str):
    """给训练进程组发 SIGINT —— 训练脚本会存盘后干净退出。"""
    try:
        pid = int(open(pid_file).read().strip())
        pgid = os.getpgid(pid)
        os.killpg(pgid, signal.SIGINT)
        return True
    except Exception as e:
        print(f"  自动暂停失败：{e}")
        return False


def guard(interval: float, out: str, warn: float, crit: float,
          pid_file: str, max_fails: int = 6):
    """守护模式：每 interval 秒采样一次，越线告警，可选自动暂停训练。"""
    fails = 0
    n = 0
    t_start = time.time()
    hottest = 0
    print(f"温度守护启动：每 {interval:g}s 采样 | 警告 ≥{warn:g}°C | "
          f"危险 ≥{crit:g}°C | 自动暂停：{'开' if pid_file else '关'}")
    print(f"日志：{out or '（不写盘）'}\n")
    try:
        while True:
            rows = query()
            ts = time.strftime("%H:%M:%S")
            if not rows:
                fails += 1
                print(colored(f"[{ts}] ⚠ NVML 无响应（连续 {fails}/{max_fails} 次）", 2),
                      flush=True)
                if fails >= max_fails:
                    print(colored(f"[{ts}] ⚠ 监控已连续 {fails} 次读不到数据，"
                                  f"可能被卡住；训练本身不受影响", 2), flush=True)
            else:
                fails = 0
                n += 1
                hottest = max([hottest] + [r["temp_c"] for r in rows])
                parts = []
                level = 0
                for r in rows:
                    lv = 2 if r["temp_c"] >= crit else 1 if r["temp_c"] >= warn else 0
                    level = max(level, lv)
                    parts.append(f"GPU{r['index']} {r['temp_c']}°C "
                                 f"{r['util_pct']}% {r['power_w']:.0f}W "
                                 f"{r['clocks_sm_mhz']}MHz")
                    if r["temp_c"] >= crit and pid_file:
                        print(colored(f"[{ts}] 🔴 GPU{r['index']} 温度 {r['temp_c']}°C "
                                      f"≥ {crit:g}°C，触发自动暂停", 2), flush=True)
                        _pause_training(pid_file)
                        pid_file = ""      # 只触发一次
                print(colored(f"[{ts}] " + " | ".join(parts), level), flush=True)
                if out:
                    write_rows(out, rows, None)
            time.sleep(interval)
    except KeyboardInterrupt:
        mins = (time.time() - t_start) / 60
        print(f"\n守护结束：采样 {n} 次 / {mins:.1f} 分钟 / 最高 {hottest}°C")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", type=float, default=0,
                   help="看板模式：每 N 秒原地刷新一次（推荐 10）")
    p.add_argument("--out", default="", help="同时写入 csv")
    p.add_argument("--summary", default="", help="汇总一个 csv 文件")
    p.add_argument("--mem-total", type=int, default=16384, help="单卡总显存 MiB")
    p.add_argument("--guard", action="store_true", help="守护模式：越线告警，可选自动暂停")
    p.add_argument("--interval", type=float, default=5, help="守护模式采样间隔秒")
    p.add_argument("--max-temp", type=float, default=82, help="警告阈值 °C")
    p.add_argument("--critical-temp", type=float, default=85, help="危险阈值 °C（触发暂停）")
    p.add_argument("--train-pid-file", default="", help="训练进程 PID 文件，用于自动暂停")
    a = p.parse_args()

    if a.summary:
        summarize(a.summary)
        return
    if a.watch:
        dashboard(a.watch, a.out, a.mem_total)
        return
    if a.guard:
        guard(a.interval, a.out, a.max_temp, a.critical_temp, a.train_pid_file)
        return
    for r in query():
        print(r)


if __name__ == "__main__":
    main()

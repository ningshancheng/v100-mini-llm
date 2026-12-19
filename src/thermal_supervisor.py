#!/usr/bin/env python3
"""热守护监督器：温度到线就暂停训练，冷却一段时间后自动续训。

工作方式：
    1. 启动训练（独立进程组，便于精准发信号）
    2. 每 N 秒采一次温度
    3. 任一卡 ≥ --max-temp → 给训练进程组发 SIGINT（训练脚本会存盘再退出）
    4. 等训练真正退出，再等 --cooldown 秒（默认 30 分钟）
    5. 带上 --resume <out_dir> 重新启动，回到第 2 步
    6. 训练自己正常结束（跑到 max_steps）→ 监督器退出

为什么不用外部 shell 循环：
    暂停必须让训练进程「存盘后退出」，而不是被 kill 掉。训练脚本已经处理了
    SIGINT（存 checkpoint 再 break），所以这里统一用信号，不用 SIGKILL。

用法：
    python thermal_supervisor.py \
        --out-dir checkpoints_full_1x \
        --max-temp 80 --cooldown 1800 \
        -- torchrun --standalone --nproc_per_node=2 train_gpt_ddp.py \
             --tokenizer Qwen/Qwen2.5-0.5B \
             --cache cache/tokens_full_qwen.bin \
             --out-dir checkpoints_full_1x \
             --per-device-batch-size 12 --max-steps 305000 ...

    # 冒烟测试（阈值 40°C、冷却 20 秒）
    python thermal_supervisor.py --out-dir /tmp/pause --max-temp 40 --cooldown 20 \
        -- torchrun ... --max-steps 200

注意：`--` 之后是训练命令；第一次启动时不带 --resume，续训时自动追加。
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

import gpu_metrics as G


def log(msg: str):
    ts = time.strftime("%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def max_temp(rows):
    return max((r["temp_c"] for r in rows), default=0)


def run_once(cmd, log_path, interval, threshold, csv_path):
    """跑一次训练，直到结束或因温度被暂停。返回 (exit_code, paused_by_temp)。"""
    logf = open(log_path, "a")
    logf.write(f"\n{'='*70}\n启动：{' '.join(cmd)}\n{'='*70}\n")
    logf.flush()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)   # 独立进程组
    log(f"训练已启动 PID={proc.pid}，日志 {log_path}")

    paused = False
    t0 = time.time()
    try:
        while proc.poll() is None:
            rows = G.query()
            if csv_path:
                G.write_rows(csv_path, rows, None)
            if rows:
                hottest = max_temp(rows)
                if hottest >= threshold:
                    log(f"🔴 温度 {hottest}°C ≥ {threshold}°C，发送 SIGINT 暂停训练")
                    paused = True
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                    # 等它存盘退出；最多 3 分钟
                    for _ in range(180):
                        if proc.poll() is not None:
                            break
                        time.sleep(1)
                    if proc.poll() is None:
                        log("⚠ 训练 3 分钟内没有退出，强制结束")
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    break
            time.sleep(interval)
    except KeyboardInterrupt:
        log("收到 Ctrl+C，暂停训练并退出监督")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=120)
        except Exception:
            pass
        logf.close()
        raise SystemExit(0)

    code = proc.poll()
    logf.close()
    mins = (time.time() - t0) / 60
    log(f"训练结束：exit={code}，本次运行 {mins:.1f} 分钟")
    return code, paused


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True, help="训练输出目录（续训从这里读 ckpt_latest）")
    p.add_argument("--max-temp", type=float, default=80.0, help="触发暂停的温度")
    p.add_argument("--cooldown", type=float, default=1800, help="冷却秒数（默认 30 分钟）")
    p.add_argument("--resume-below", type=float, default=0,
                   help="冷却后必须低于此温度才续训（默认 = 阈值-5，防止抖动）")
    p.add_argument("--max-extra-cool", type=float, default=0,
                   help="温度不降时最多额外等待秒数；0 = 一直等（默认，绝不强启）")
    p.add_argument("--interval", type=float, default=5.0, help="采样间隔秒")
    p.add_argument("--log", default="", help="训练日志路径（默认 <out-dir>/train.log）")
    p.add_argument("--csv", default="", help="温度轨迹 CSV（默认 <out-dir>/temp_trace.csv）")
    p.add_argument("--max-cycles", type=int, default=100, help="最多暂停-恢复轮数")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- 之后是训练命令")
    a = p.parse_args()

    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        p.error("缺少训练命令，请放在 -- 之后")

    if a.resume_below <= 0:
        a.resume_below = a.max_temp - 5
    out_dir = os.path.abspath(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    log_path = a.log or os.path.join(out_dir, "train.log")
    csv_path = a.csv or os.path.join(out_dir, "temp_trace.csv")

    log(f"监督启动：阈值 {a.max_temp}°C | 冷却 {a.cooldown/60:.0f} 分钟 | "
        f"采样 {a.interval}s | 输出 {out_dir}")

    for cycle in range(a.max_cycles):
        if cycle > 0:
            latest = os.path.join(out_dir, "ckpt_latest.pt")
            if not os.path.exists(latest):
                log(f"❌ 找不到 {latest}，无法续训，退出")
                return 1
            run_cmd = cmd if "--resume" in cmd else cmd + ["--resume", out_dir]
            log(f"第 {cycle} 次续训（从 {latest}）")
        else:
            run_cmd = cmd

        code, paused = run_once(run_cmd, log_path, a.interval, a.max_temp, csv_path)

        if not paused:
            log(f"训练正常结束（exit={code}），监督器退出")
            return code or 0

        cool = a.cooldown
        log(f"进入冷却：先等 {cool/60:.0f} 分钟，之后必须 < {a.resume_below:g}°C 才续训"
            f"（不达标就一直等，绝不强启）")
        t_end = time.time() + cool
        while time.time() < t_end:
            rows = G.query()
            if rows:
                log(f"  冷却中：{max_temp(rows)}°C，还剩 {(t_end-time.time())/60:.0f} 分钟")
            time.sleep(min(300, max(5, t_end - time.time())))

        # 冷却结束不等于温度已降下来：必须低于 resume_below 才重启，避免「一启动就再暂停」的抖动
        waited = 0.0
        while True:
            rows = G.query()
            t = max_temp(rows) if rows else None
            if t is None:
                log("  读不到温度，保守起见再等 60 秒")
            elif t < a.resume_below:
                log(f"  冷却完成：{t}°C < {a.resume_below:g}°C，准备续训")
                break
            else:
                log(f"  仍 {t}°C ≥ {a.resume_below:g}°C，继续冷却")
            if a.max_extra_cool > 0 and waited >= a.max_extra_cool:
                log(f"  ⚠ 额外冷却已满 {waited/60:.0f} 分钟，带警告强行续训")
                break
            time.sleep(60)
            waited += 60

    log("达到最大轮数，退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

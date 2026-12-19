# 2×V100 16GB：硬件实测、坑与容量边界

> 这台机器是 **2 × Tesla V100-SXM2-16GB（Volta / sm70）**，ECC 开启，单卡可用约 15.8 GiB；
> 只有 **1 条活动 NVLink**（约 25.8 GB/s）。本文记录实测参数、精度基准和容量探针，
> 都是“为后续 6L/12L/16L 训练做决策”的依据。

## 1. 硬件一览

| 项目 | 值 |
|---|---|
| GPU | 2 × Tesla V100-SXM2-16GB，Volta / sm70，80 SM/卡 |
| 单卡显存 | 16384 MiB（ECC 开启，PyTorch 可用约 15.8 GiB） |
| 卡间互联 | `NV1`：仅 1 条活动 NVLink，25.781 GB/s；P2P 实测拷贝约 16.4 GB/s |
| CPU / 内存 | 18 核 / 36 线程 Xeon E5-2686 v4；62 GiB 内存 |
| 磁盘 | `/mnt/models` 440 G，其中约 348 G 可用（训练时） |
| 软件栈 | Driver 580.178.04；PyTorch 2.5.1+cu124；cuDNN 9.1.0；Python 3.12.3 |
| 训练环境 | `/mnt/models/venv-llm`（本机路径；新机器请自行建 venv） |

> 完整的 `nvidia-smi` / `lscpu` / `free` / 算力采样记录见原仓库 `HARDWARE.md`。
> 本仓库只保留结论与复测命令，不依赖原仓库路径。

## 2. 精度：只用 fp16

V100 没有原生 bf16 / TF32 硬件单元。torch 2.5 在 sm70 上调用
`torch.cuda.is_bf16_supported()` **会返回 True**（走仿真路径），但实测慢 8.8 倍：

| 4096³ 矩阵乘 | 耗时 | 算力 | 结论 |
|---|---:|---:|---|
| **fp16** | 1.53 ms | **89.7 TFLOPS** | ✅ 正常（约 SXM2 理论值 72%） |
| bf16 | 13.50 ms | 10.2 TFLOPS | ❌ 仿真，慢 8.8 倍 |

因此：

- 训练/评测统一 `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`；
- 不要相信 V100 上的 `is_bf16_supported()`，也不要把“自动回退 fp16”当成已实现的保护；
- 不要装 `flash-attn`（需要 sm80+）；用 `F.scaled_dot_product_attention`；
- **不要装 CUDA 13 的 torch wheel**（Volta 已被移除，会报 `no kernel image is available`）；
  cu118 / cu121 / cu124 都可以，本项目实际环境是 cu124 + torch 2.5.1。

## 3. 这台机器的五个坑

1. **bf16 假支持**：见上。任何“传 bf16 会自动回退”的旧文档都不可信，统一显式用 fp16。
2. **`nvidia-smi` / NVML 在训练中可能锁死**：本机有 NVML 把驱动内核锁卡的病史。
   训练期间不要常驻 `nvtop` / 高频 `nvidia-smi` 轮询；需要采样时用
   `src/gpu_metrics.py` 的一次性子进程 + 超时方案，读不到就丢一行，不拖住训练。
3. **只有 1 条 NVLink**：SXM2 标准 6 条链路的带宽在这里只有约 1/12。
   DDP 对这个尺寸（0.12–0.35B）足够；再大就要考虑梯度累积/FSDP/换卡。
   `NCCL_P2P_DISABLE=1` 或 `NCCL_P2P_LEVEL=LOC` 会走主机内存，吞吐约减半。
4. **文件沙箱会伪装成 GPU 故障**：受限沙箱下 `nvidia-smi` 报 NVML 初始化失败、
   CUDA 报 error 304；这是权限问题，不是卡坏。
5. **数据不能一次性读进内存**：32 GB 语料全部 `np.load` 会吃满 62 GiB 内存；
   `TokenDataset` 用 `np.memmap` 按窗口读取，token 缓存落盘为 `.bin`（Qwen 词表用 uint32）。

## 4. 容量边界：能塞多大

口径：fp16、AdamW fp32 状态、DDP、block 512、Qwen 151,665 词表、每步 24,576 token、
训练时停掉 web。以下均为 **5 步显存探针**（不训练、不存盘），不是收敛结果：

| 配置 | 总参数 | 块参数 | 峰值显存/卡 | 判定 |
|---|---:|---:|---:|---|
| 12L / 768 | 318.4M | 85.0M | 13.44 GiB | 可跑，已跑 10k pilot |
| 14L / 768 | 332.5M | 99.2M | 13.95 GiB | 可跑 |
| **16L / 768** | **346.7M** | **113.4M** | **14.46 GiB** | **采用**（留约 1.3 GiB） |
| 18L / 768 | 360.9M | 127.5M | 14.96 GiB | bs8 上限（只剩约 0.8 GiB） |
| 20L / 768 | 375.0M | 141.7M | — | OOM（`loss_chunk=512` 仍 OOM） |
| 12L × 宽 832 | 352.6M | 99.8M | 14.23 GiB | 可跑 |
| 12L × 宽 896 | 387.9M | 115.7M | 15.05 GiB | 可跑（较紧） |
| 12L × 宽 1024 | 462.2M | 151.1M | — | bs8 OOM；bs4 时 12.98 GiB |

如果把 microbatch 降到 bs4（accum6 补回每步 token），显存上限可到
**38L / 502.6M**（15.07 GiB）；但这只是“塞得进去”，训练时间会明显变长，
且深度稳定性未验证。**加宽/加高都不会改变现有 checkpoint 的尺寸，扩容必须重训。**

选择 16L 而不是 18L 的原因：18L 只剩 0.8 GiB，web/其它进程稍有占用就 OOM；
16L 留 1.3 GiB 余量，训练 305k 步实测峰值 14.46 GiB，全程稳定。

## 5. 据此采用的正式配置

| 项 | 6L 全量 | 12L pilot | 16L 全量 |
|---|---|---|---|
| 层 / 宽 / 头 | 6 / 768 / 12 | 12 / 768 / 12 | 16 / 768 / 12 |
| 总参数（块参数） | 275.9M（42.5M） | 318.4M（85.0M） | 346.7M（113.4M） |
| 每步 token | 24,576（bs12×accum2×2） | 24,576（bs8×accum3×2） | 24,576（bs8×accum3×2） |
| 峰值显存/卡 | 14.55 GiB | 13.44 GiB | 14.46 GiB |
| 精度 / 上下文 | fp16 / 512 | fp16 / 512 | fp16 / 512 |

详细结果见 [03-pretraining.md](03-pretraining.md)；工程优化见 [02-optimization.md](02-optimization.md)；
启动与复现见 [08-runbook.md](08-runbook.md)。

## 6. 复测命令

```bash
nvidia-smi
nvidia-smi topo -m
nvidia-smi nvlink -s
lscpu | grep -E 'Model name|Core|Thread|NUMA'
free -g
df -h /mnt/models

# torch / fp16 基准
python - <<'PY'
import torch, time
print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU{i}: {p.name} | {p.total_memory/1024**3:.1f} GiB | sm{p.major}{p.minor}")
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(5): a @ b
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(20): a @ b
torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 20
print(f"fp16 4096^3: {dt*1000:.2f} ms -> {2*4096**3/dt/1e12:.1f} TFLOPS")
PY
```

> 原仓库 `HARDWARE.md` 还记录了 `nvidia-smi nvlink -s`、P2P 拷贝、`torch.cuda.get_device_capability` 等
> 更细的采样结果；本仓库只复述影响决策的数字。

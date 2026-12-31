# 训练结果（供访问）

> **436M / 10B token / 512 上下文中文 mini-LLM，P2b 为 436M 线最终冻结版。**
> 在线测试台：<https://ningshancheng.top>　·　代码与完整报告：<https://github.com/ningshancheng/v100-mini-llm>
> 本仓库不含权重与原始数据；完整评测 CSV 在 [`results/`](results/)，方法/口径见 [`docs/`](docs/)。

## 1. 一句话

在 **2×V100-SXM2-16GB** 上从零完成 pretrain → SFT → P2b（冻结）；内部 400 题（160 固定 + 240 隐藏）AI 初评合并 **12.55/20**，
160 题 **13.81/20**、隐藏 **11.72/20**；stop **70.0%**、续写 stop **100%**、minimind 身份残留 **0**。
公开 benchmark（自写脚本，非官方 harness）显示 436M/10B 的公开知识/数学/代码仍在**地板附近**：
C-Eval、CMMLU、MMLU 接近 25% 随机线，GSM8K 0.7–2.0%，HumanEval 0/80。**SFT 改善行为，不增加知识；RL/RFT 在 436M 上边际收益低。**

## 2. 内部评测（P2b 轮，同轮 AI 盲评；不可跨轮比较）

| 模型 | 160 题 | 隐藏 240 | 合并 400 | 自动 stop% | 续写 stop% |
|---|---:|---:|---:|---:|---:|
| **32k-P2b（最终）** | **13.81** | **11.72** | **12.55** | **70.0%** | **100%** |
| 32k-P2 | 13.56 | 11.63 | 12.40 | 71.0% | 100% |
| 32k-mix | 13.68 | 11.51 | 12.38 | 60.2% | 100% |
| 16L-SFT-v3 | 12.41 | 10.89 | 11.50 | 76.5% | 0% |

- 合并 A/B（n=400）：P2b vs 16L **62.4%**（CI 57.8–66.9）；vs P2 51.9%、vs mix 53.1%（后两者统计打平/仅略优）。
- P2b 分项（160 / 隐藏）：写作 13.10 / 10.87；指令 13.30 / 10.50；自我介绍 16.55 / 14.20；续写 13.15 / 11.87；
  数学 12.80 / 9.73；代码 12.20 / 9.33；多轮 14.90 / 13.60；常识 14.45 / 13.63。
- P2b 自动指标：合并 avg 95.6 字、rep4 0.050、echo 4.0%；隐藏数学 9.73（较 P2 10.60 回落），隐藏代码 9.33。
- 合并 400 四维：相关性 3.25 / 流畅度 3.68 / **正确性 2.06** / 格式 3.56（满分 5）。**正确性仍低，不是可靠问答模型。**

## 3. 公开 benchmark（base / P2b；自写脚本，非官方 harness）

| 基准 | base | P2b | 参考 |
|---|---:|---:|---|
| C-Eval（中文，1,346） | 26.15% | 24.67% | 随机 25% |
| CMMLU（中文，500 抽样） | 24.0% | 27.0% | 随机 25% |
| MMLU（英文，500 抽样） | 23.0% | 23.4% | 随机 25%；SmolLM2-360M-Instruct 32.8 / Qwen2.5-0.5B-Instruct 31.7 |
| GSM8K（150 抽样） | 0.67–2.0% | 0.67–1.33% | SmolLM2-360M-Instruct 7.43 / Qwen2.5-0.5B-Instruct 26.8 |
| HumanEval（80 抽样） | 0/80 | 0/80 | — |

- 口径：512 上下文使 MMLU 约 1 shot、GSM8K 0–1 shot（公开数多为 5-shot），**我们的数字偏保守**；
  但 C-Eval/CMMLU 已 4–5 shot 仍近随机，说明公开知识/数学/代码短板真实存在。
- 同规模强数据模型：SmolLM2-360M 约 4T token、Qwen2.5-0.5B 约 18T token；本模型 **10B token**（相差 400–1800×）。
- 详情/复现：[docs/18-public-benchmark.md](docs/18-public-benchmark.md)、[docs/20-model-ceiling.md](docs/20-model-ceiling.md)。

## 4. RFT 小试点

MathInstruct 选择题 n=120、N=4：candidate acceptance **13.3%**、at-least-one **32.5%**、4 候选全错 **67.5%**；
0–400 题交叉验证 14.4% / 35.5%。流程可跑，但在这版 base 上产出效率低，**未启动 RFT SFT**；详见 [docs/19-rft-pilot.md](docs/19-rft-pilot.md)。

## 5. 数据与训练

- 预训练：32k 词表 `zh32k_mix_v1` + monkey 5B / FineWeb-Edu-Chinese v2 5B → 10B token；32L×1024（436.2M）400k 步 / 9.8304B token；纯 120h30m；Xid 0。
- P2b SFT：**890,744 条 / 232.27M token**（train 881,824 / val 8,920）；55,114 步 / 1 epoch；纯 5h23m；loss 1.8554；eval 1.6427。
  组成：v3_nomind 350k + v4b 350k + P2 定向 82.8k（gaokao/COIG/identity/ending）+ 新增 79.1k（MOSS 写作、COIG-Writer、MathInstruct、R1-short、OpenScience、identity2）+ EOS 续写 20k。
- 详细配方与数据许可：[docs/17-p2b-data-and-run.md](docs/17-p2b-data-and-run.md)、[NOTICE.md](NOTICE.md)。

## 6. 文件入口

- 模型/冻结记录：[FREEZE.md](FREEZE.md)（P2b checkpoint SHA-256；权重不随 Git 分发）
- 报告：[README.md](README.md)、[docs/16](docs/16-p2-data-and-run.md)、[docs/17](docs/17-p2b-data-and-run.md)、[docs/18](docs/18-public-benchmark.md)、[docs/19](docs/19-rft-pilot.md)、[docs/20](docs/20-model-ceiling.md)、[docs/21](docs/21-rental-cost-estimate.md)
- 评测 CSV：`results/eval/sft-p2b-160/`、`sft-p2b-hidden/`、`sft-p2b-final/`、`public-benchmark/`、`rft-pilot/`
- 部署：在线测试台 <https://ningshancheng.top>；部署方案 [deploy/README.md](deploy/README.md)

## 7. 边界

- 436M/10B/512 线已冻结（不再追加 pretrain/SFT/RFT）；下一步是换强 base（Qwen2.5-0.5B/1.5B、Qwen3-0.6B/1.7B）做同题对照。
- 这是研究/学习型小模型测试台，不是可靠产品；数学/代码/事实请核对；AI 初评、单 seed、单次采样；公开 benchmark 非官方 harness。
- 权重、原始数据、原始 benchmark 数据不随仓库分发；`results/` 为实验证据，可能含错误/复读/旧身份模板。

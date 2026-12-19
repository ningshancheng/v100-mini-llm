# NOTICE — 来源、许可与致谢

本仓库是一个独立工程仓库，记录在 2×Tesla V100-SXM2-16GB 上从零做中文 mini-LLM
预训练、SFT、评测与本地服务的实践。部分模型代码与训练思路改编自下列上游项目。
本仓库整体以 **Apache License 2.0** 发布，许可证全文见 [LICENSE](LICENSE)。

## LLMs-Zero-to-Hero

- 项目：<https://github.com/bbruceyuan/LLMs-Zero-to-Hero>
- 作者：chaofa（bbruceyuan）
- 许可：Apache License 2.0
- 关系：`src/train_gpt_ddp.py` 中的 GPT 模型结构（`GPTConfig`、`CausalSelfAttention`、
  `FeedForward`、`Block`、`GPT`）改编自该项目的教学 notebook `src/video/build_gpt.ipynb`。
  本仓库做了大幅重写与扩展：双卡 DDP、SDPA 融合注意力、fp16、分块交叉熵、
  memmap token 缓存、checkpoint/续训、`--stop-step`、Qwen 分词器支持、
  `torch.compile`、吞吐/MFU/显存统计、GPU 指标采样与停止信号处理等。
  本仓库不包含该 notebook 原文；上游的 LICENSE 已随本仓库保留。

## minimind

- 项目：<https://github.com/jingyaogong/minimind>
- 作者：jingyaogong
- 许可：Apache License 2.0
- 关系：`src/train_gpt_sft.py` 的 SFT 做法（Qwen chat 模板、只对 assistant 段算 loss、
  较低学习率）参考了 minimind 的 `trainer/train_full_sft.py` 与 `dataset/lm_dataset.py`；
  代码为独立重写。minimind 的 `sft_t2t_mini.jsonl` 仅在本机实验中使用，未随本仓库分发。

## 模型、分词器与工具

- 使用 Qwen2.5-0.5B tokenizer（词表 151,665）：
  <https://github.com/QwenLM/Qwen2.5>（Apache License 2.0）。模型主体为自研 GPT 结构，
  不是 Qwen2 架构；本仓库不分发模型权重。
- 训练/评测依赖 PyTorch、Transformers、NumPy、tiktoken、pyarrow、matplotlib，
  许可归各自项目所有。

## 数据

- 本仓库**不分发**任何原始训练数据、token 缓存、checkpoint 或模型权重。
- 预训练语料使用 Mobvoi 序列猴子开放语料（中文通用文本）：
  <https://github.com/mobvoi/seq-monkey-data>，该数据集整体采用 Apache License 2.0。
- SFT v3 使用过以下公开数据源，许可与使用条件以各自数据集卡/仓库为准：

| 数据源 | 用途 | 许可（据本地记录；使用前请复核） |
|---|---|---|
| BAAI/COIG | SFT v3（exam / human value / leetcode / CCMC） | 数据集卡 Apache-2.0；LeetCode 子集源自 CC-BY-SA-4.0 的 doocs/leetcode，须遵守该子集许可 |
| CohereLabs/aya_dataset（中文子集） | SFT v3 | Apache-2.0（据本地记录） |
| Mutonix/RefGPT-Fact（中文） | SFT v3 | Apache-2.0（据本地记录） |
| dlface/CodeFeedback-Filtered-Instruction-Chinese | SFT v3 | Apache-2.0（据本地记录） |
| ALmonster/MathInstruct-Chinese | SFT v4 评估/计划 | 本地记录为 MIT；上游各子集许可见原数据集 |
| minimind `sft_t2t_mini.jsonl` | SFT v1–v3 | 来源为 minimind；其数据混合许可需以 minimind 说明为准；**不随本仓库分发** |

- 这些数据仅用于本地实验；引用它们不代表本仓库再分发数据。完整数据清单与审计记录见
  [docs/06-data.md](docs/06-data.md) 与 [results/reports/](results/reports/)。

## 生成内容声明

`results/` 中的样例、评测输出与部分报告包含模型生成的文本，不代表真实人物观点或事实；
部分内容含 base 模型的复读、事实错误或旧身份模板（minimind），仅作为实验证据保留。

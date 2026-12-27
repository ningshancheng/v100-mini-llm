# SFT v4：错误分类、v4 训练回退与 v4b 修复

> 结论：**v4 已训练并评测，但相对 v3 回退，不作为默认模型。**
> 根因是本地数据里含 **20,677 行空 assistant**（20,845 个空消息），模型学会在 assistant 段
> 直接输出 EOS（160 题中 16 条空输出，中文常识 12/20）。v4b 已修数据并启动重训，
> 但训练开始约 2 分钟后被 SIGTERM 中断（step 400/46,742，无 checkpoint），**v4b 未完成、未评测**。
> 这正是“v3 仍是默认候选”的原因，也是后续必须补的实验。

## 1. v3 的错误分类（160 题，AI 初评）

以 `correctness ≤ 2` 作为“答错/基本不可用”的粗代理；这是从
`results/eval/sft-v3-160/scoring_blind.csv` 重算的，不是严格人工标注。

| 错误类型 | 证据 | 例子 | v4 动作 |
|---|---|---|---|
| 事实/常识错误 | 中文常识 19/20 corr≤2（15 条 corr=1） | “中国的首都是上海”；“闰年二月有 11/12 天” | COIG exam/RefGPT 上采样；事实 QA 必须可核验 |
| 数学推理错误 | 数学 20/20 corr≤2（17 条 corr=1） | “1+1 等于 12”；百分比不会算 | 引入 MathInstruct 中文；带步骤的数学题 |
| 代码错误 | 代码 20/20 corr≤2；stop 全程题 25% | `is_prime` 报错；list/tuple 题生成 string 代码 | 短代码子集 + 可执行/可验证题；512 下长代码不可用 |
| 身份残留 | 自我介绍 18/20 出现 minimind / MiniMind / jingyaogong | “我是 minimind……我虽然不是 AI” | 删旧身份（28,042 条）+ 造 1k 统一身份对话 |
| 指令/格式失败 | 指令遵循 14/20 fmt≤2，12/20 corr≤2 | 要求 JSON/YAML 却输出说明或乱码 | 新建带 validator 的格式任务 |
| 续写退化/角色侵入 | 续写退化 15/20 corr≤2；总分 10.30 < 16L-base 10.95 | 续写题回“我很乐意为您提供建议…” | 混入约 20k 条预训练续写；测 eos_weight 1.0/2.0/3.0 |
| 提前收尾/空转 | 写作 16/20 字数<80；8/20 以“好的/当然”开头 | “好的，请稍等…”后直接结束 | 过滤只应答不给内容的样本；eos_weight 不要盲目 3.0 |
| 重复/退化 | 代码 rep4 0.206、续写 0.236；整体 0.088 | 代码/续写仍循环 | 继续高复读过滤；分类单独看 rep4 |
| 多轮不完整 | 多轮 10/20 corr≤2，但总分 14.45 最高 | 回答过短/未完成 | 保留 CCMC/RefGPT；补多轮延续 |

汇总：**corr≤2 111/160（69.4%）**；rel≤2 79/160；fmt≤2 60/160；flu≤2 22/160。
完整分类表：[`results/data/sft_v4_error_taxonomy.csv`](../results/data/sft_v4_error_taxonomy.csv)。

## 2. 数据构成（P1 实际产物）

P1 完成了 MathInstruct 过滤、CodeFeedback/leetcode 短子集、本地 550k 降采样、1k 统一身份、
5k 格式、19,912 条短代码、20k 续写；P2 构建 `cache/sft_v4` 并训练 v4。最终 v4 目标/实际约 **807,702** 条：

| 来源 | 实际条数 | 说明 |
|---|---:|---|
| 本地 `local_550k` | 550,000 | 清身份后随机降采样；已移除评测 prompt 重叠 |
| MathInstruct 中文 | 50,000 | 中文比例 ≥0.2、chat token ≤512 |
| CodeFeedback 短代码 | 7,706 | 代码块、≤512、去占位/拒绝词 |
| COIG leetcode 短代码 | 2,000 | ≤512 |
| 统一身份 | 1,000 | 统一自称“AI 助手”，无 minimind |
| 格式任务 | 5,000 | JSON/YAML/表格/列表/CSV，逐条解析校验 |
| 短代码（合成） | 19,912 | 公式/工具/条件，全部用示例参数执行校验 |
| 续写（raw） | 20,000 | 从预训练 cache 抽 420-token 窗口切分 |
| 复用 v3 外部（COIG/Aya/RefGPT） | 152,084 | Aya 1 条评测重叠已剔除 |
| **chat + continuation 合计** | **807,702** | chat 787,702 + continuation 20,000 |

- chat 经 tokenize/清洗后：**733,389 条 / 195.55M token**（train 729,738 / val 3,651）；
  续写保留 19,842 条 / 8.32M token；最终 cache `cache/sft_v4`：
  **753,231 条（train 749,580 / val 3,651）/ 203.87M token**。
- 完整清单：[`results/data/sft_v4_data_inventory.csv`](../results/data/sft_v4_data_inventory.csv)。

## 3. v4 训练与评测结果（2026-12-19）

配置：16L 305k base，2 卡 DDP，bs8/卡，`max_steps=46,848`（约 1 个 sample epoch），
lr 1e-5、warmup 50、eos_weight 3.0、dropout 0；纯训练 **223.2 分钟**；最终训练 loss 2.3690
（eos_weight=3.0 加权 CE），最后 eval step 46,000 val_loss 2.1477（新 val，不可与 v3 直接比）。
最终 checkpoint：`checkpoints_sft_v4/sft_step46848.pt`（3.9GB）；**保留作对照**。
训练日志：`results/logs/sft_v4_train.log`。

160 题、temp 0.7 / top_k 50 / max_tokens 120 / 1 次采样，与 v3 同口径：

| 模型 | 自动 rep4 | 自动 stop% | AI 总分/20 | corr≤2 |
|---|---:|---:|---:|---:|
| **16L-SFT-v3** | 0.088 | 73% | **12.01** | 112/160 |
| 16L-SFT-v4 | 0.093 | 71% | 11.26 | 106/160 |
| 6L-SFT-v1 | 0.212 | 33% | 8.97 | 133/160 |

配对 AI 盲评 A/B（同轮）：

- **16L SFT v4 vs 16L SFT v3：46.6%**（95% CI 39.7%–53.4%），55 胜 / 39 平 / 66 负
- 16L SFT v4 vs 6L SFT v1：72.2%（65.6%–78.4%）
- 16L SFT v3 vs 6L SFT v1：80.0%（74.1%–85.6%）

分类上 v4 在代码 8.40（v3 8.20）、多轮 14.40（14.30）、指令 11.00（10.90）、自我介绍 14.65（14.00）
略好，但在 **中文常识 7.70（v3 13.40）**、数学 11.80（12.25）、写作 11.80（12.00）、续写 10.35（11.05）更差。
身份问题已修好：v4 输出 `minimind` 残留 **0**（v3 为 18/20 自我介绍）。

**根因**：`local_550k` 保留 20,677 行空 assistant（20,845 个空消息）；v4 的本地 JSONL 直接降采样，
没有做 v3 converter 的空 content 归一化。训练打包时空 assistant 仍保留 `<|im_end|>` label，
模型学会在 assistant 段直接输出 EOS；160 题中出现 **16 条空输出（中文常识 12/20）**，
是中文常识从 13.40 掉到 7.70 的主因。

产物：`results/eval/sft-v4-160/`（outputs / report / scoring / final_report）。
评测日志：`results/logs/sft_v4_eval_160.log`。

## 4. v4b：修空 assistant 后重建数据（训练被中断）

- 从原始 `sft_t2t_mini.jsonl`（905,718 行）重新构建本地数据：
  - 删身份命中 **28,042**（按原始行 `minimind|jingyaogong`，含 `reasoning_content` 中的命中）
  - 删空 assistant **33,161**
  - 删与评测 prompt 完全重叠 **10**
  - 剩余 **844,505**，固定 seed 抽 550,000 → `local_550k_clean.jsonl`
- chat 来源 787,702 条；tokenize 后 783,046 条 / 224.01M token；clean 后 731,673 条
  （train 728,030 / val 3,643）；续写 19,842 条；合并后 `cache/sft_v4b`：
  **751,515 条（train 747,872 / val 3,643）/ 207.75M token**。
- 训练：基座 `checkpoints_16l_pilot/ckpt_step305000.pt`，2 卡 DDP，bs8/卡，
  `max_steps=46,742`，lr 1e-5、warmup 50、eos_weight 3.0；探针 50 步约 28.8k tok/s、
  显存 11.96 GiB/卡。**2026-12-20 00:00 北京时间启动，00:02:24 被 SIGTERM 中断，
  只跑到 step 400/46,742，没有 checkpoint，未评测**（当时让位给随后开始的 32k/32L 实验）。
  探针/训练日志：`results/logs/sft_v4b_probe.log`、`results/logs/sft_v4b_train.log`。

> 复现说明：v4b 重建脚本 `scripts/build_sft_v4_local_clean.py` 固定 seed=20261219，
> 过滤计数与上表完全一致（905,718 → 28,042 → 33,161 → 10 → 844,505 → 550,000）；
> 当时实际使用的 55 万条抽样 seed 未记录，与脚本重跑结果有 532,028 条重叠，属抽样差异，
> 不影响“空 assistant 已过滤”的结论。

## 5. 判断与下一步

- **v3 仍是默认候选**；v4 只在 v4 vs 6L-v1 上保持明显优势，对 v3 是回退，不能上线。
- 数据侧教训：**过滤/归一化必须作用于最终打包的每一行**；空 assistant 这类“看起来无害”
  的样本会通过 EOS label 直接教坏模型。
- v4b 数据已就绪但训练中断，**没有结果**；下一步应重跑 v4b 训练 + 同一 160 题盲评，
  确认是否回到 v3 以上；再决定是否继续堆数据。
- 统一身份 1k 已把 minimind 残留清零；事实/数学/代码仍弱，且 512 上下文对长代码/长答案
  是硬约束（CodeFeedback 93.4% >512）。
- 32k 新 base（32L×1024，见 [10-32k-32l-pretraining.md](10-32k-32l-pretraining.md)）尚未做 SFT；
  若切 32k 词表，所有 SFT 数据需要用 `zh32k_mix_v1` 重新 tokenize，v3/v4 的 Qwen 词表结论
  不能直接迁移（需要重训 SFT + 重评）。
- 暂不做 PPO/RLHF；先补人工抽查、多 seed/多温度、max_tokens=300，以及事实/代码/数学专项评测。

相关：[SFT](04-sft.md)、[评测](05-evaluation.md)、[数据](06-data.md)、[32k 预训练](10-32k-32l-pretraining.md)。

# P0 + P1 执行记录（2026-12-28）

> 依据 [13-capability-report-and-plan.md](13-capability-report-and-plan.md) 的 P0/P1 计划执行；
> 目标：先做评估/推理侧（P0），再跑“v3 数据在新 32k base 上重编码”的对照 SFT（P1 实验 1）。
> 所有时间为 UTC（括号内北京时间）。

## P0：评估与推理侧

### P0-1 错误分类

- 对 160 题 v4b 输出生成 `src/video/runs/sft_v4b_32k_eval_160/error_taxonomy_v4b.csv`：
  每行含 id/category/prompt/总分/4 维分/stop/rep4/多标签 `labels`/`primary`。
- 标签计数（多标签，n=160）：`did_not_stop` 76、`corr=1` 64、`bad_format` 44、`off_topic` 28、
  `high_rep4` 21、`math_error` 19、`code_error` 15、`continuation_degradation` 15、`factual_error` 14、
  `instruction_not_followed` 12、`writing_quality` 12、`multi_turn_context` 7、`identity_issue` 5、`ok` 35。
- 结论：**收尾失败（76/160）比正确答案错误覆盖更广**；正确性错误集中在数学(19)、代码(15)、常识(14)、续写(15)；
  没有问题时只有 35/160。

### P0-2 隐藏题集（240 条，不参与训练）

- 文件：`results/eval/hidden_prompts.jsonl`；8 类 × 30 条：
  `h-self-01..30`、`h-know-01..30`、`h-write-01..30`、`h-code-01..30`、`h-math-01..30`、
  `h-inst-01..30`、`h-multi-01..30`、`h-cont-01..30`。
- 由 4 个独立 AI 子任务起草，人工/程序校验：240 行、id 唯一、messages/continue 结构合法；
  **与现有 160 题 user/prompt 精确重复 0 条**；与训练集 1,017,299 条 prompt 字符串精确重复 0 条。
- 局限：AI 生成、非人工精审；用于同轮模型比较，不做跨轮绝对分比较。

### P0-3 解码参数扫描（160 题，单模型 v4b；自动指标）

| 配置（penalty / eos_bias / scope） | 平均字数 | rep4 | 复读提问% | 正常结束% | tok/s |
|---|---:|---:|---:|---:|---:|
| 1.0 / 0.0 / all（原评测基线） | 119 | 0.124 | 2% | 52% | 43 |
| 1.0 / 2.0 / gen | 116 | 0.122 | 2% | 53% | 43 |
| **1.1 / 2.0 / gen（Web 默认）** | 117 | **0.066** | 2% | **56%** | 41 |
| 1.2 / 2.5 / gen | 114 | **0.037** | 2% | **61%** | 38 |
| 1.1 / 2.0 / all | 115 | 0.067 | 1% | 57% | 42 |

- rep4 的改善主要来自 **repetition_penalty=1.1**（1.0+eos_bias 2.0 只有 0.122）；eos_bias 单独贡献很小。
- **AI 盲评（4 评判员 ×120 行，独立一轮）**：

| 配置 | 总分/20 | 相关性 | 流畅度 | 正确性 | 格式 | A/B vs 原基线 |
|---|---:|---:|---:|---:|---:|---|
| base（1.0/0/all） | 12.89 | 3.41 | 3.54 | 2.16 | 3.77 | — |
| **pen11（1.1/2.0/gen，Web 默认）** | **13.27** | 3.48 | 3.73 | 2.26 | 3.80 | **56.2%**（CI 50.0–62.5；64/52/44） |
| pen12（1.2/2.5/gen） | 13.26 | 3.48 | 3.71 | 2.22 | 3.85 | 56.9%（CI 50.0–63.4；73/36/51） |

- pen12 vs pen11：50.3%（CI 44.1–56.6，55/51/54）= 打平；pen12 自动指标更好但 AI 无显著增益，且代码/数学略降。
- **决定**：P1 评测统一采用 **penalty 1.1 / eos_bias 2.0 / penalty_scope=gen**（与 Web 默认一致），
  这是零训练收益；原 160 题基线 AI 12.54 与 decode 轮 base 12.89 属不同评判轮，**不可跨轮比较**。
- 产物：`src/video/runs/sft_v4b_32k_decode_ai/`（outputs、盲评、final_report）；各配置原始输出在
  `sft_v4b_32k_decode_*`。

## P1：v3 数据在 32k base 上重编码 + 对照 SFT（实验 1）

### P1-1 v3 数据重编码（`zh32k_mix_v1`）

- 源：`/mnt/models/data/sft_v3_mix/mixed.jsonl`（1,175,046 条）；`val.jsonl` 单独 tokenize 得到可用 val。
- 对齐口径：`--prepare` + `clean_sft_mix --eos-id 2 --max-rep 0.30 --val-count 4600`。

| 项 | v3 数据（新 32k） | v4b 数据（新 32k，对照） |
|---|---:|---:|
| prepare 可用（train+val） | 1,119,331（跳过 55,715） | 1,136,825（Qwen 版） |
| clean 后样本 | **883,111**（train 879,468 / val 3,643） | 709,567（706,119 / 3,448） |
| token | 261,604,164 | 204,459,249 |
| 512 截断丢弃（train） | **214,995** | 73,723 |
| rep4 丢弃（train） | 20,268 | 16,741 |
| 1 epoch 步数（bs8×2） | **54,966** | 44,132 |

- `sft_v3_32k` 的 512 截断丢弃远高于 v4b（21.5 万 vs 7.4 万）：v3 里长答案/长代码更多，
  这会影响“v3 数据是否更好”的归因（若 v3_32k 表现不如预期，截断是混杂因素之一）。
- 产物：`src/video/cache/sft_v3_32k.{ids.i32,labels.i32,offsets.i64,meta.json}`；日志
  `src/video/runs/sft_v3_32k_prepare.log`、`sft_v3_32k_clean.log`。

### P1-2 对照训练（v3_32k）

- 单元 `llm-sft-v3-32k`；日志 `src/video/runs/sft_v3_32k_train.log`；输出 `src/video/checkpoints_sft_v3_32k/`。
- 配置：base=32L mix 400k；bs8×2；54,966 步 ≈ 1 epoch；lr 1e-5、warmup 50、eos_weight 3.0、dropout 0；
  eval 每 2k、save 每 20k；GPU 180W；`llm-web` 训练期间停止，结束后由 `restore-web-after-sft-v3-32k` 恢复。
- 结果：**2026-12-28 09:11:19Z 结束，rc=0**；纯训练 **325.2 分钟（5h25m）**；最终训练 loss **1.7063**；
  训练 eval 2k 1.9271 → 20k 1.6283 → 40k 1.5445 → **54k 1.5284**；显存峰值 12.83 GiB/卡；Xid 0；
  `llm-web` 于 09:11:44Z 自动恢复，watcher 已退出。
- 评测：160 题 + 隐藏 240 题均已完成；AI 盲评结果与结论见 **[15-p1-results.md](15-p1-results.md)**（v3 12.68 vs v4b 12.86，A/B 略偏 v4b；v3 stop/rep4/指令/常识更好，但 minimind 身份泄漏）。
- P1-1 结果见 [15-p1-results.md](15-p1-results.md)：160 题 AI 12.68 vs v4b 12.86（v3 48.8%）；隐藏集 10.68 vs 10.77；v3 stop/rep4/指令更好，但有 minimind 泄漏。
- P1 第二项 `llm-sft-v3v4mix-32k`（v3_nomind+v4b 50/50 + 新 10B 续写 + eos_weight 4.5）已完成：
  **2026-12-28 15:07:26Z 结束，rc=0，53,742 步，纯训练 317.9 分钟，最终 loss 1.8108**；
  160/隐藏评测与 AI 盲评完成，结果与结论见 [15-p1-results.md](15-p1-results.md)（合并 400 题：mix 12.19 / v4b 12.08 / v3 11.90 / 16L 11.33；mix vs v4b 49.4% 并列）。
- **P0+P1 已完成**；建议以 mix 作为 P2 起点、v4b 回退，暂不切 `llm-web` 默认；后续进入 P2 定向补数据。

### 磁盘清理

为 P1 腾空间（`/mnt/models` 由 19GB 空闲 → **117GB 空闲**）：
- 删除 `checkpoints_sft_v3` 除最终 `sft_step58291.pt` 外的 12 个中间 ckpt（约 46GB）；
- 删除 `checkpoints_sft_v4b_32k` 的 15k/30k（保留 final+latest，约 9.8GB）；
- 删除旧实验目录 `checkpoints_32k_32l`、`checkpoints_32k_36l`、`checkpoints_32k_64l`（约 43GB）。
- 保留：32L mix 400k/latest/398k、16L-SFT-v3 最终权重、v4b_32k final+latest、v4（16L）最终权重。

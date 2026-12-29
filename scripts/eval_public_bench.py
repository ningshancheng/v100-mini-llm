#!/usr/bin/env python3
"""公开 benchmark 小规模定位：C-Eval / CMMLU / MMLU / GSM8K / HumanEval。

用法（单模型；base 与 SFT 各起一个进程并行跑，分卡）：
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_public_bench.py \
      --model "32k-base=checkpoints_32k_32l_mix/ckpt_step400000.pt" --mode base --out runs/bench_base.json
  CUDA_VISIBLE_DEVICES=1 python scripts/eval_public_bench.py \
      --model "32k-p2b=checkpoints_sft_p2b_mix_32k/sft_step55114.pt" --mode chat --out runs/bench_p2b.json
口径：
- MC（C-Eval/CMMLU/MMLU）：log-likelihood 选 A/B/C/D；few-shot 从 dev 同科目取，最多 5 个；
  512 上下文放不下时自动减少 shot 数（记录平均 shots）。base 用 raw prompt；SFT 用 chat template。
- GSM8K：4-shot（放不下则减少），greedy，max_new=160，抓 "#### 数字" 或最后一个数字，exact match。
- HumanEval：subset，greedy，max_new=200，提取代码执行测试（timeout 5s）。
注意：与公开模型报告的口径（5-shot/不同 prompt/不同 harness）不完全一致，仅作定位参考。
公开数据（C-Eval val/dev、CMMLU、MMLU test/dev、GSM8K test/train、HumanEval test）需自行放到
`data/bench/`（文件名见 docs/18-public-benchmark.md），不随仓库分发。
"""
from __future__ import annotations
import argparse, csv, json, os, random, re, subprocess, sys, tempfile, time
from collections import defaultdict
import pyarrow.parquet as pq
import torch

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, 'src'))
import train_gpt_ddp as T

# 公开基准 parquet 不随仓库分发；默认放 data/bench，可用 BENCH_DIR 覆盖。
# 数据来源与下载命令见 docs/18-public-benchmark.md。
BENCH = os.environ.get('BENCH_DIR', os.path.join(ROOT, 'data', 'bench'))

def load_model(spec):
    name, _, path = spec.partition('=')
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    cfg = T.GPTConfig(**ck['config'])
    model = T.GPT(cfg); model.load_state_dict(ck['model'])
    model.to('cuda', dtype=torch.float16).eval()
    tok_spec = (ck.get('args') or {}).get('tokenizer', 'Qwen/Qwen2.5-0.5B')
    kind, tok = T.load_tokenizer(tok_spec)
    del ck
    stop = set()
    for s in ['<|im_end|>', '<|endoftext|>']:
        try:
            i = tok.convert_tokens_to_ids(s)
            if i is not None and i >= 0: stop.add(int(i))
        except Exception: pass
    return name or os.path.basename(path), model, cfg, tok, stop

def chat_prompt(tok, user):
    return tok.apply_chat_template([{'role': 'user', 'content': user}], tokenize=False, add_generation_prompt=True)

def enc(tok, text):
    return tok.encode(text, add_special_tokens=False)

def gen_greedy(model, cfg, tok, prompt_ids, max_new, stop):
    if not prompt_ids: prompt_ids = [0]
    cur = torch.tensor([prompt_ids], device='cuda', dtype=torch.long)
    out = []
    t0 = time.perf_counter()
    for _ in range(max_new):
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
            logits, _ = model(cur[:, -cfg.block_size:])
        nxt = int(torch.argmax(logits[0, -1].float()))
        if nxt in stop: break
        out.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device='cuda', dtype=torch.long)], dim=1)
    return tok.decode(out, skip_special_tokens=True), len(out), round(time.perf_counter()-t0, 2)

def logprob_option(model, cfg, tok, prompt_ids, letter):
    oids = enc(tok, letter)
    x = prompt_ids + oids
    if len(x) > cfg.block_size:
        x = x[-cfg.block_size:]
        # prompt 被截断时无法准确定位；调用方应已保证长度
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        logits, _ = model(torch.tensor([x], device='cuda', dtype=torch.long))
    logits = logits[0].float()
    lp = 0.0
    base = len(x) - len(oids)
    for j, oid in enumerate(oids):
        pos = base + j - 1
        lp += float(torch.log_softmax(logits[pos], dim=-1)[oid])
    return lp

# ---------------- 数据 ----------------
def load_ceval():
    test = pq.read_table(f'{BENCH}/ceval_val.parquet').to_pylist()
    dev = pq.read_table(f'{BENCH}/ceval_dev.parquet').to_pylist()
    def subj(x): return x['id'].rsplit('-', 1)[0]
    dev_by = defaultdict(list)
    for d in dev: dev_by[subj(d)].append(d)
    return test, dev_by, subj

def load_cmmlu():
    test = []; dev_by = defaultdict(list)
    tdir = f'{BENCH}/cmmlu/test'; ddir = f'{BENCH}/cmmlu/dev'
    for fn in sorted(os.listdir(tdir)):
        if not fn.endswith('.csv'): continue
        subj = fn[:-4]
        for row in csv.DictReader(open(os.path.join(tdir, fn), encoding='utf-8')):
            test.append({'question': row['Question'], 'A': row['A'], 'B': row['B'], 'C': row['C'], 'D': row['D'],
                         'answer': row['Answer'].strip().upper(), 'subject': subj})
        p = os.path.join(ddir, fn)
        if os.path.exists(p):
            for row in csv.DictReader(open(p, encoding='utf-8')):
                dev_by[subj].append({'question': row['Question'], 'A': row['A'], 'B': row['B'], 'C': row['C'], 'D': row['D'],
                                     'answer': row['Answer'].strip().upper()})
    return test, dev_by, lambda x: x['subject']

def load_mmlu():
    test = pq.read_table(f'{BENCH}/mmlu_test.parquet').to_pylist()
    dev = pq.read_table(f'{BENCH}/mmlu_dev.parquet').to_pylist()
    dev_by = defaultdict(list)
    for d in dev:
        d2 = {'question': d['question'], **{k: d['choices'][i] for i, k in enumerate('ABCD')},
              'answer': 'ABCD'[int(d['answer'])]}
        dev_by[d['subject']].append(d2)
    return test, dev_by, lambda x: x['subject']

def mc_block(q, opts, answer, english=False):
    qlabel = 'Question' if english else '题目'
    alabel = 'Answer' if english else '答案'
    if isinstance(answer, int): answer = 'ABCD'[answer]
    answer = str(answer).strip().upper()
    s = f'{qlabel}: {q}\nA. {opts["A"]}\nB. {opts["B"]}\nC. {opts["C"]}\nD. {opts["D"]}\n{alabel}: {answer}\n\n'
    return s

def build_mc_prompt(tok, mode, english, subj, q, opts, shots, max_prompt=508):
    # 返回 (prompt_ids, used_shots)；从 5 个 shot 递减直到适配 512
    for k in range(min(5, len(shots)), -1, -1):
        use = shots[:k]
        if english:
            instr = f'The following is a multiple choice question about {subj}. Answer with the letter A, B, C, or D.\n\n'
            head = instr
            qtext = f'Question: {q}\nA. {opts["A"]}\nB. {opts["B"]}\nC. {opts["C"]}\nD. {opts["D"]}\nAnswer:'
        else:
            head = '以下是中国关于该科目的单项选择题，请从 A/B/C/D 中选出正确答案。\n\n'
            qtext = f'题目：{q}\nA. {opts["A"]}\nB. {opts["B"]}\nC. {opts["C"]}\nD. {opts["D"]}\n答案：'
        if mode == 'chat':
            user = head + ''.join(mc_block(s['question'], s, s['answer'].upper(), english) for s in use) + qtext
            user += '\n请只输出正确选项的字母（A/B/C/D）。'
            ids = enc(tok, chat_prompt(tok, user))
        else:
            text = head + ''.join(mc_block(s['question'], s, s['answer'].upper(), english) for s in use) + qtext
            ids = enc(tok, text)
        if len(ids) + 2 <= max_prompt:
            return ids, k
    # 极端：截断
    return ids[-max_prompt:], 0

def extract_number(s):
    if not s: return None
    if '####' in s:
        s = s.split('####')[-1]
    nums = re.findall(r'-?\d[\d,]*(?:\.\d+)?', s.replace('$', ''))
    if not nums: return None
    try: return float(nums[-1].replace(',', ''))
    except Exception: return None

def solve_gsm(model, cfg, tok, stop, mode, tests, train, n, rng, max_new=160):
    shots = [train[i] for i in rng.sample(range(len(train)), 4)]
    rows = []
    for item in rng.sample(tests, n):
        q = item['question'].strip(); gold = extract_number(item['answer'])
        for k in range(min(4, len(shots)), -1, -1):
            use = shots[:k]
            if mode == 'chat':
                user = ('请解答下面的数学题，写出简要步骤，最后用“#### 数字”给出最终答案。\n\n'
                        + ''.join(f'Q: {s["question"]}\nA: {s["answer"]}\n\n' for s in use)
                        + f'Q: {q}\nA:')
                ids = enc(tok, chat_prompt(tok, user))
            else:
                prompt = ''.join(f'Q: {s["question"]}\nA: {s["answer"]}\n\n' for s in use) + f'Q: {q}\nA:'
                ids = enc(tok, prompt)
            if len(ids) <= 380:
                break
        # 生成
        out, ntok, secs = gen_greedy(model, cfg, tok, ids, max_new, stop)
        pred = extract_number(out)
        ok = pred is not None and gold is not None and abs(pred - gold) < 1e-4
        rows.append({'ok': ok, 'used_shots': k, 'pred': pred, 'gold': gold, 'out': out[:160]})
    acc = sum(1 for r in rows if r['ok']) / max(len(rows), 1)
    return {'n': len(rows), 'acc': round(acc, 4), 'avg_shots': round(sum(r['used_shots'] for r in rows)/max(len(rows),1), 2),
            'examples_fail': [r for r in rows if not r['ok']][:3], 'examples_ok': [r for r in rows if r['ok']][:2]}

def extract_code(prompt, out, entry):
    s = out.strip()
    m = re.search(r'```(?:python)?\s*(.*?)```', s, re.S)
    if m: s = m.group(1).strip()
    if f'def {entry}' in s:
        return s
    # 只补全函数体：prompt 结尾通常有 docstring/换行
    return prompt.rstrip('\n') + '\n' + s

def solve_humaneval(model, cfg, tok, stop, mode, tests, n, rng, max_new=200):
    rows = []
    for item in rng.sample(tests, n):
        prompt = item['prompt']; entry = item['entry_point']; test = item['test']
        if mode == 'chat':
            user = ('请补全下面这个 Python 函数，只输出完整可运行的 Python 代码（包含函数定义），不要输出解释。\n```python\n'
                    + prompt + '\n```')
            ids = enc(tok, chat_prompt(tok, user))
        else:
            ids = enc(tok, prompt)
        if len(ids) > 460: ids = ids[-460:]
        out, ntok, secs = gen_greedy(model, cfg, tok, ids, max_new, stop)
        code = extract_code(prompt, out, entry)
        full = code + '\n' + test + f'\ncheck({entry})\n'
        ok = False; err = ''
        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, 'sol.py'); open(fp, 'w', encoding='utf-8').write(full)
            try:
                r = subprocess.run([sys.executable, fp], cwd=td, timeout=5, capture_output=True, text=True)
                ok = (r.returncode == 0)
                if not ok: err = (r.stderr or '')[-200:]
            except subprocess.TimeoutExpired:
                err = 'timeout'
            except Exception as e:
                err = str(e)[:200]
        rows.append({'task': item['task_id'], 'ok': ok, 'err': err})
    acc = sum(1 for r in rows if r['ok']) / max(len(rows), 1)
    return {'n': len(rows), 'pass@1': round(acc, 4), 'examples_fail': [r for r in rows if not r['ok']][:3]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode', choices=['base','chat'], default='chat')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ceval', type=int, default=0)
    ap.add_argument('--mmlu', type=int, default=500)
    ap.add_argument('--cmmlu', type=int, default=500)
    ap.add_argument('--gsm8k', type=int, default=150)
    ap.add_argument('--humaneval', type=int, default=80)
    ap.add_argument('--seed', type=int, default=20261229)
    ap.add_argument('--tasks', default='ceval,mmlu,cmmlu,gsm8k,humaneval')
    args = ap.parse_args()
    rng = random.Random(args.seed)
    t0 = time.time()
    name, model, cfg, tok, stop = load_model(args.model)
    print(f'loaded {name} mode={args.mode} block={cfg.block_size} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M', flush=True)
    res = {'model': name, 'mode': args.mode, 'ckpt': args.model, 'seed': args.seed, 'block': cfg.block_size, 'tasks': {}}
    tasks = set(args.tasks.split(','))
    # MC
    for tname, loader, english, limit in [('ceval', load_ceval, False, args.ceval), ('cmmlu', load_cmmlu, False, args.cmmlu), ('mmlu', load_mmlu, True, args.mmlu)]:
        if tname not in tasks: continue
        test, dev_by, subj_fn = loader()
        if limit and limit < len(test): test = rng.sample(test, limit)
        correct = 0; shots_used = []; t1 = time.time(); n = 0
        for item in test:
            subj = subj_fn(item)
            q = item['question'].strip()
            if tname == 'mmlu':
                opts = {k: item['choices'][i] for i, k in enumerate('ABCD')}
                ans = 'ABCD'[int(item['answer'])]
            else:
                opts = {k: str(item[k]) for k in 'ABCD'}; ans = str(item['answer']).strip().upper()
            shots = dev_by.get(subj, [])
            ids, used = build_mc_prompt(tok, args.mode, english, subj, q, opts, shots)
            shots_used.append(used)
            scores = {L: logprob_option(model, cfg, tok, ids, L) for L in 'ABCD'}
            pred = max(scores, key=scores.get)
            correct += int(pred == ans); n += 1
            if n % 100 == 0:
                print(f'  {tname} {n}/{len(test)} acc={correct/n:.3f} avg_shots={sum(shots_used)/len(shots_used):.1f} {time.time()-t1:.0f}s', flush=True)
        res['tasks'][tname] = {'n': n, 'acc': round(correct/max(n,1), 4), 'avg_shots': round(sum(shots_used)/max(len(shots_used),1), 2),
                               'seconds': round(time.time()-t1, 1)}
        print(tname, res['tasks'][tname], flush=True)
    # GSM8K
    if 'gsm8k' in tasks and args.gsm8k:
        train = pq.read_table(f'{BENCH}/gsm8k_train.parquet').to_pylist()
        test = pq.read_table(f'{BENCH}/gsm8k_test.parquet').to_pylist()
        r = solve_gsm(model, cfg, tok, stop, args.mode, test, train, args.gsm8k, rng)
        res['tasks']['gsm8k'] = r; print('gsm8k', {k: v for k, v in r.items() if not k.startswith('examples')}, flush=True)
    if 'humaneval' in tasks and args.humaneval:
        test = pq.read_table(f'{BENCH}/humaneval_test.parquet').to_pylist()
        r = solve_humaneval(model, cfg, tok, stop, args.mode, test, args.humaneval, rng)
        res['tasks']['humaneval'] = r; print('humaneval', {k: v for k, v in r.items() if not k.startswith('examples')}, flush=True)
    res['seconds'] = round(time.time()-t0, 1)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(res, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('saved', args.out, 'total_sec', res['seconds'])

if __name__ == '__main__':
    main()

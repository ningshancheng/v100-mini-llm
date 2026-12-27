#!/usr/bin/env python3
"""SFT v4 P1 过滤：MathInstruct 中文、CodeFeedback 短代码、COIG leetcode 短样本、本地降采样。"""
from __future__ import annotations
import argparse, json, os, random, re, time
from collections import Counter
import pyarrow.parquet as pq
from transformers import AutoTokenizer

OUT = os.environ.get("SFT_V4_DIR", "data/sft_v4")
EXT = os.environ.get("EXTERNAL_SFT_DIR", "data/external_sft")
MATH = f"{EXT}/MathInstruct-zh/mathinstruct-zh.parquet"
CF = f"{EXT}/CodeFeedback-zh/CodeFeedback-Filtered-Instruction-Chinese.jsonl"
LC = f"{EXT}/COIG/leetcode_instructions.jsonl"
LOCAL = f"{OUT}/local_no_identity.jsonl"
EOS='<|im_end|>\n'
PLACEHOLDER=re.compile(r'TODO|待补|待完善|省略|placeholder|无法提供|无法完成|无法回答|抱歉', re.I)

def chat_len(msgs, tok):
    n=0
    for m in msgs:
        role=m['role']; c=m['content']
        n += len(tok.encode(f'<|im_start|>{role}\n', add_special_tokens=False))
        n += len(tok.encode(c, add_special_tokens=False))
        n += len(tok.encode(EOS, add_special_tokens=False))
    return n

def cjk_ratio(s):
    return sum(1 for ch in s if '\u4e00' <= ch <= '\u9fff') / max(len(s),1)

def norm(msgs):
    out=[]
    for m in msgs:
        if not isinstance(m,dict): continue
        role=m.get('role'); c=m.get('content') or ''
        if role not in ('system','user','assistant') or not c.strip(): continue
        out.append({'role':role,'content':c.strip()})
    return out if any(m['role']=='assistant' for m in out) and any(m['role']=='user' for m in out) else None

def run_math(tok, args):
    t=pq.read_table(MATH); d=t.to_pydict(); N=t.num_rows
    rng=random.Random(args.seed); qualified=[]
    for i in range(N):
        msgs=norm(d['messages'][i] or [])
        if not msgs: continue
        if cjk_ratio(' '.join(m['content'] for m in msgs)) < 0.2: continue
        if chat_len(msgs, tok) > 512: continue
        qualified.append(msgs)
    print('math qualified',len(qualified),'of',N,flush=True)
    if len(qualified) > args.math_n:
        qualified=rng.sample(qualified, args.math_n)
    with open(f'{OUT}/mathinstruct_50k.jsonl','w',encoding='utf-8') as f:
        for m in qualified:
            f.write(json.dumps({'conversations':m,'source':'mathinstruct_zh'},ensure_ascii=False)+'\n')
    return {'raw':N,'qualified':len(qualified),'written':len(qualified)}

def run_codefeedback(tok, args):
    rows=[json.loads(l) for l in open(CF,encoding='utf-8')]
    N=len(rows); rng=random.Random(args.seed); qualified=[]; flags=Counter()
    for d in rows:
        out=d.get('output') or ''; inp=d.get('input') or ''
        msgs=[{'role':'user','content':inp},{'role':'assistant','content':out}]
        if '```' not in out: flags['no_code']+=1; continue
        if PLACEHOLDER.search(out): flags['placeholder']+=1; continue
        if chat_len(msgs,tok)>512: flags['>512']+=1; continue
        qualified.append(msgs)
    print('codefeedback qualified',len(qualified),'of',N,dict(flags),flush=True)
    if len(qualified) > args.code_n:
        qualified=rng.sample(qualified, args.code_n)
    with open(f'{OUT}/codefeedback_short.jsonl','w',encoding='utf-8') as f:
        for m in qualified:
            f.write(json.dumps({'conversations':m,'source':'codefeedback_zh_short'},ensure_ascii=False)+'\n')
    return {'raw':N,'qualified':len(qualified),'written':len(qualified),'flags':dict(flags)}

def run_leetcode(tok, args):
    rows=[json.loads(l) for l in open(LC,encoding='utf-8')]
    N=len(rows); rng=random.Random(args.seed); qualified=[]
    for d in rows:
        user=((d.get('instruction') or '')+'\n\n'+(d.get('input') or '')).strip()
        out=(d.get('output') or '').strip()
        if not user or not out: continue
        msgs=[{'role':'user','content':user},{'role':'assistant','content':out}]
        if chat_len(msgs,tok)>512: continue
        qualified.append(msgs)
    print('leetcode qualified',len(qualified),'of',N,flush=True)
    if len(qualified) > args.leetcode_n:
        qualified=rng.sample(qualified, args.leetcode_n)
    with open(f'{OUT}/leetcode_short.jsonl','w',encoding='utf-8') as f:
        for m in qualified:
            f.write(json.dumps({'conversations':m,'source':'coig_leetcode_short'},ensure_ascii=False)+'\n')
    return {'raw':N,'qualified':len(qualified),'written':len(qualified)}

def run_local(args):
    # 随机降采样；剔除 160 题评测集中出现过的用户 prompt，避免 train/eval 泄漏。
    rng=random.Random(args.seed)
    eval_prompts=set()
    for line in open('scripts/sft_eval_prompts.jsonl',encoding='utf-8'):
        rec=json.loads(line)
        if rec.get('kind')=='chat':
            for m in rec['messages']:
                if m.get('role')=='user': eval_prompts.add(m['content'].strip())
    lines=[]
    with open(LOCAL,encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            d=json.loads(line)
            users=[m.get('content','').strip() for m in d.get('conversations',[]) if m.get('role')=='user']
            if any(u in eval_prompts for u in users): continue
            lines.append(line)
    N=len(lines)
    if args.local_n < N:
        idxs=sorted(rng.sample(range(N), args.local_n))
    else:
        idxs=list(range(N))
    with open(f'{OUT}/local_550k.jsonl','w',encoding='utf-8') as f:
        for i in idxs: f.write(lines[i])
    return {'raw':N,'written':len(idxs)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--math-n',type=int,default=50000)
    ap.add_argument('--code-n',type=int,default=10000)
    ap.add_argument('--leetcode-n',type=int,default=2000)
    ap.add_argument('--local-n',type=int,default=550000)
    ap.add_argument('--only',default='all')
    ap.add_argument('--seed',type=int,default=20261219)
    args=ap.parse_args(); os.makedirs(OUT,exist_ok=True)
    tok=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B',trust_remote_code=True)
    res={}
    if args.only in ('all','math'): res['mathinstruct']=run_math(tok,args)
    if args.only in ('all','code'): res['codefeedback']=run_codefeedback(tok,args)
    if args.only in ('all','leetcode'): res['leetcode']=run_leetcode(tok,args)
    if args.only in ('all','local'): res['local']=run_local(args)
    with open(f'{OUT}/filter_meta_{args.only}.json','w',encoding='utf-8') as f:
        json.dump(res,f,ensure_ascii=False,indent=2)
    print(json.dumps(res,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

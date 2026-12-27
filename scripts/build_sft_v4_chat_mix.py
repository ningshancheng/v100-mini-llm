#!/usr/bin/env python3
"""把 SFT v4 的 chat 来源合并成 train/val JSONL；val 按 source+index 哈希抽，避免评测 prompt。"""
import json, os, zlib, collections
BASE = os.environ.get('SFT_V4_DIR', 'data/sft_v4')
FILES=[
 ('local',f'{BASE}/local_550k_clean.jsonl'),
 ('mathinstruct_zh',f'{BASE}/mathinstruct_50k.jsonl'),
 ('codefeedback_zh_short',f'{BASE}/codefeedback_short.jsonl'),
 ('coig_leetcode_short',f'{BASE}/leetcode_short.jsonl'),
 ('identity_clean',f'{BASE}/identity_1k.jsonl'),
 ('format_5k',f'{BASE}/format_5k.jsonl'),
 ('short_code_synthetic',f'{BASE}/short_code_20k.jsonl'),
 ('reused',f'{BASE}/reused_v3_external.jsonl'),
]
eval_prompts=set()
for line in open('scripts/sft_eval_prompts.jsonl',encoding='utf-8'):
    r=json.loads(line)
    if r.get('kind')=='chat':
        for m in r['messages']:
            if m.get('role')=='user': eval_prompts.add(m['content'].strip())
out_train=f'{BASE}/chat_mix_train.jsonl'; out_val=f'{BASE}/chat_mix_val.jsonl'
counts=collections.Counter(); val=0; train=0; overlaps=0; val_mod=200
with open(out_train,'w',encoding='utf-8') as ft, open(out_val,'w',encoding='utf-8') as fv:
    for src,path in FILES:
        if not os.path.exists(path):
            print('MISSING',path); continue
        n=0
        for i,line in enumerate(open(path,encoding='utf-8')):
            if not line.strip(): continue
            d=json.loads(line)
            srcname=d.get('source') or src
            users=[m.get('content','').strip() for m in d.get('conversations',[]) if m.get('role')=='user']
            if any(u in eval_prompts for u in users):
                overlaps+=1; continue
            if 'source' not in d: d['source']=srcname
            is_val=(zlib.crc32(f'{src}:{i}'.encode()) % val_mod == 0)
            (fv if is_val else ft).write(json.dumps(d,ensure_ascii=False)+'\n')
            counts[src]+=1; n+=1
            (val:=val+1) if is_val else (train:=train+1)
        print(src,n,'cumulative',sum(counts.values()),flush=True)
print('train',train,'val',val,'total',train+val,'overlaps_removed',overlaps,'sources',dict(counts))

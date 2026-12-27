#!/usr/bin/env python3
"""把 raw prompt/completion 续写数据编码成 ids/labels，并合并进 SFT v4 cache。"""
import json, os, time
import numpy as np
from transformers import AutoTokenizer
OUT = os.environ.get('SFT_V4_CONT_OUT', 'cache/sft_v4_cont')
SRC = os.environ.get('SFT_V4_CONT_SRC', 'data/sft_v4/continuation_20k.jsonl')
TOKENIZER = os.environ.get('TOKENIZER', 'Qwen/Qwen2.5-0.5B')
tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
def rep4(x):
    if len(x)<8: return 0.0
    grams=[tuple(x[i:i+4]) for i in range(len(x)-3)]
    return 1.0-len(set(grams))/len(grams)
offs=[0]; n=0; drop_rep=0; drops=0; toks=0
with open(OUT+'.ids.i32','wb') as fi, open(OUT+'.labels.i32','wb') as fl:
    for line in open(SRC,encoding='utf-8'):
        if not line.strip(): continue
        d=json.loads(line); p=d['prompt']; c=d['completion']
        pi=tok.encode(p,add_special_tokens=False); ci=tok.encode(c,add_special_tokens=False)
        if not pi or not ci:
            drops+=1; continue
        ids=pi+ci; labels=[-100]*len(pi)+ci
        if len(ids)>512:
            ids=ids[:512]; labels=labels[:512]
            if all(v==-100 for v in labels): drops+=1; continue
        if rep4([v for v in labels if v!=-100])>0.30:
            drop_rep+=1; continue
        fi.write(np.asarray(ids,dtype=np.int32).tobytes())
        fl.write(np.asarray(labels,dtype=np.int32).tobytes())
        offs.append(offs[-1]+len(ids)); toks+=len(ids); n+=1
np.asarray(offs,dtype=np.int64).tofile(OUT+'.offsets.i64')
meta={'samples':n,'n_val':0,'tokens':toks,'max_seq_len':512,'tokenizer':TOKENIZER,'drop_rep4':drop_rep,'drops':drops,'kind':'raw_continuation'}
json.dump(meta,open(OUT+'.meta.json','w'),ensure_ascii=False,indent=2)
print('continuation',meta,'seconds',round(time.time()-time.time(),1))

#!/usr/bin/env python3
"""RFT 小试点：用当前 P2b 对 MathInstruct 选择题采样 N 个候选，按标准选项字母验证，统计 acceptance。
只做 acceptance 测量与 accepted 样本导出；不启动训练。
"""
import argparse, json, os, random, re, sys, time
from collections import Counter
import torch, pyarrow.parquet as pq
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1]); sys.path.insert(0, os.path.join(ROOT,'src'))
import train_gpt_ddp as T

def load(spec):
    name,_,path=spec.partition('='); path=os.path.join(ROOT,path) if not os.path.isabs(path) else path
    ck=torch.load(path,map_location='cpu',mmap=True,weights_only=False); cfg=T.GPTConfig(**ck['config']); m=T.GPT(cfg); m.load_state_dict(ck['model']); m.to('cuda',dtype=torch.float16).eval()
    kind,tok=T.load_tokenizer((ck.get('args') or {}).get('tokenizer','Qwen/Qwen2.5-0.5B')); del ck
    stop={int(tok.convert_tokens_to_ids(s)) for s in ['<|im_end|>','<|endoftext|>'] if tok.convert_tokens_to_ids(s) is not None}
    return m,cfg,tok,stop

def gold_letter(a):
    m=re.findall(r'答案[是为：:]\s*[（(]?([A-E])[）)]?', a)
    if not m: m=re.findall(r'选项\s*[（(]?([A-E])[）)]?\s*是正确', a)
    if not m: return None
    return m[-1].upper()

def gen(model,cfg,tok,stop,ids,max_new,temp,topk,rng):
    cur=torch.tensor([ids],device='cuda',dtype=torch.long); out=[]; g=torch.Generator(device='cpu').manual_seed(rng.randrange(1<<30))
    for _ in range(max_new):
        with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.float16):
            logits,_=model(cur[:,-cfg.block_size:])
        lg=logits[0,-1].float()/max(temp,1e-5)
        if topk:
            v,_=torch.topk(lg,min(topk,lg.size(-1))); lg[lg<v[-1]]=-float('inf')
        nxt=int(torch.multinomial(torch.softmax(lg,dim=-1).cpu(),1,generator=g))
        if nxt in stop: break
        out.append(nxt); cur=torch.cat([cur,torch.tensor([[nxt]],device='cuda',dtype=torch.long)],dim=1)
    return tok.decode(out,skip_special_tokens=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default='checkpoints_sft_p2b_mix_32k/sft_step55114.pt'); ap.add_argument('--n',type=int,default=500); ap.add_argument('--num',type=int,default=4); ap.add_argument('--max-new',type=int,default=64); ap.add_argument('--temp',type=float,default=0.8); ap.add_argument('--topk',type=int,default=50); ap.add_argument('--seed',type=int,default=20261229); ap.add_argument('--out',default='runs/rft_math_pilot_accepted.jsonl'); ap.add_argument('--summary',default='runs/rft_math_pilot.json'); ap.add_argument('--mathinstruct-parquet',default='data/p2/mathinstruct/mathinstruct-zh.parquet'); ap.add_argument('--used-train',default='data/p2/p2b_mathinstruct.jsonl'); ap.add_argument('--hidden',default='results/eval/hidden_prompts.jsonl'); args=ap.parse_args()
    rng=random.Random(args.seed); model,cfg,tok,stop=load(args.model)
    used=set()
    for line in open(args.used_train,encoding='utf-8'):
        r=json.loads(line); used.add(r['conversations'][0]['content'].strip())
    blocked=set()
    for p in [os.path.join(ROOT,'scripts/sft_eval_prompts.jsonl'), os.path.join(ROOT,args.hidden)]:
        for line in open(p,encoding='utf-8'):
            r=json.loads(line)
            if r.get('kind')=='continue': blocked.add(r['prompt'].strip())
            else:
                for m in r['messages']:
                    if m['role']=='user': blocked.add(m['content'].strip())
    rows=pq.read_table(args.mathinstruct_parquet).to_pylist()
    cand=[]
    for d in rows:
        msgs=d.get('messages') or []
        if len(msgs)<2: continue
        q=(msgs[0].get('content') or '').strip(); a=(msgs[-1].get('content') or '').strip()
        if '(A)' not in q or '(B)' not in q or q in used or q in blocked: continue
        g=gold_letter(a)
        if g is None: continue
        cand.append({'q':q,'gold':g})
    print('candidates',len(cand),flush=True); rng.shuffle(cand); cand=cand[:args.n]
    t0=time.time(); acc=Counter(); atleast=0; n=0; accepted=0; per_letter=Counter(); rows_out=[]
    for item in cand:
        q=item['q']; g=item['gold']; per_letter[g]+=1
        user=q+'\n请只输出正确选项的字母（A/B/C/D/E）。'
        text=tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
        ids=tok.encode(text,add_special_tokens=False)[-512:]
        got=[]; ok_any=False
        for j in range(args.num):
            out=gen(model,cfg,tok,stop,ids,args.max_new,args.temp,args.topk,rng)
            m=re.search(r'[A-E]',out.upper())
            got.append(m.group(0) if m else '?')
            if m and m.group(0)==g:
                ok_any=True; accepted+=1
                rows_out.append({'conversations':[{'role':'user','content':q},{'role':'assistant','content':out.strip()}],'source':'rft_mathinstruct','gold':g})
        acc[sum(1 for x in got if x==g)]+=1; atleast+=int(ok_any); n+=1
        if n%100==0: print(f'  {n}/{len(cand)} atleast={atleast/n:.3f} cand_acc={accepted/(n*args.num):.3f} {time.time()-t0:.1f}s',flush=True)
    summary={'model':args.model,'n':n,'num_candidates':args.num,'temp':args.temp,'max_new':args.max_new,'gold_letters':dict(per_letter),'accepted_candidates':accepted,'candidate_acceptance':round(accepted/(n*args.num),4),'atleast_one_correct_rate':round(atleast/n,4),'correct_counts_dist':dict(sorted(acc.items())),'seconds':round(time.time()-t0,1)}
    json.dump(summary,open(args.summary,'w'),ensure_ascii=False,indent=2)
    with open(args.out,'w',encoding='utf-8') as f:
        for r in rows_out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(summary,flush=True)
if __name__=='__main__': main()

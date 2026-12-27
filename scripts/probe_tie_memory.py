#!/usr/bin/env python3
"""探测 32k 共享 embedding 模型的显存上限：单卡模拟每卡 bs。"""
import argparse, gc, torch
import sys
sys.path.insert(0, 'src')
import train_gpt_ddp as T

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--n-layer',type=int,required=True)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--seq',type=int,default=512)
    ap.add_argument('--vocab',type=int,default=32000)
    ap.add_argument('--tie',action='store_true')
    ap.add_argument('--accum',type=int,default=1)
    ap.add_argument('--steps',type=int,default=2)
    a=ap.parse_args()
    torch.manual_seed(0)
    cfg=T.GPTConfig(block_size=a.seq,n_layer=a.n_layer,n_head=12,n_embd=768,dropout=0.1,vocab_size=a.vocab,loss_chunk=2048,tie_embeddings=a.tie)
    model=T.GPT(cfg).cuda()
    n=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=6e-4,betas=(0.9,0.95),weight_decay=0.1)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    x=torch.randint(0,a.vocab,(a.batch_size,a.seq),device='cuda')
    y=torch.randint(0,a.vocab,(a.batch_size,a.seq),device='cuda')
    for _ in range(a.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            with torch.amp.autocast('cuda',dtype=torch.float16):
                _,loss=model(x,y)
            scaler.scale(loss/a.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    print(f'RESULT layers={a.n_layer} bs={a.batch_size} vocab={a.vocab} tie={a.tie} params={n/1e6:.1f}M peak_alloc={torch.cuda.max_memory_allocated()/2**30:.2f}GiB peak_reserved={torch.cuda.max_memory_reserved()/2**30:.2f}GiB')
if __name__=='__main__': main()

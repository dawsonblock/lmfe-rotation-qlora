"""Verify the standalone checkpoint and compare output lengths on identical prompts."""
import argparse
import gc
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer
from peft import PeftModel
import matched
from sweep import score_generation, write, read

def tokenizer(path):
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    return tok

def length_check(path, adapter, rows):
    print('32-token generation:', path, adapter, len(rows),flush=True)
    tok=tokenizer(path)
    model=matched.load(path)
    if adapter:model=PeftModel.from_pretrained(model,str(adapter))
    model.eval()
    samples=[]
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            batchrows=rows[start:start+8]
            batch=tok([r['prompt'] for r in batchrows],padding=True,add_special_tokens=False,return_tensors='pt').to(model.device)
            output=model.generate(**batch,max_new_tokens=32,do_sample=False,pad_token_id=tok.eos_token_id)
            tokens=output[:,batch['input_ids'].shape[1]:]
            prefixes={k:tok.batch_decode(tokens[:,:k],skip_special_tokens=True) for k in [1,8,32]}
            for i,r in enumerate(batchrows):
                rgx=r'(?<!\w)'+re.escape(r['answer'])+r'(?!\w)'
                samples.append(dict(subject=r['subject'],reference=r['answer'],completion=prefixes[32][i],hit={k:bool(re.search(rgx,v[i],re.I)) for k,v in prefixes.items()}))
    print('Completed length comparison',flush=True)
    return dict(n=len(samples),counts={k:sum(r['hit'][k] for r in samples) for k in (1,8,32)},predictions=samples)

def retention(path, rows):
    print('Science retention:',path,flush=True)
    model=matched.load(path).eval()
    preds=[]
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            chunk=rows[start:start+8]
            kw,_,_=matched.inputs(chunk)
            logits=matched.next_logits(model,kw)
            for r,v in zip(chunk,logits):
                preds.append(r['choices'][int(v[r['choices']].argmax().item())])
    return dict(n=len(rows),correct=sum(p==r['target'] for p,r in zip(preds,rows)),predictions=preds)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['baseline','finish'])
    parser.add_argument('--base',type=Path,required=True)
    args=parser.parse_args()
    inp=Path('inputs')
    root=Path('out')
    rows=read(inp/'test.json')
    counts=Counter()
    subset=[]
    for r in rows:
        if counts[r['relation']]<16:subset.append(r)
        counts[r['relation']]+=1
    assert len(subset)==256
    if args.phase=='baseline':
        write(Path('baseline-lengths.json'),length_check(args.base,None,subset))
        write(Path('baseline-retention.json'),retention(args.base,read(inp/'retention.json')))
        return
    selection=read(root/'choice.json')
    winner=selection['winner']
    standalone=Path('standalone-model')
    print('Exporting validation winner',winner,flush=True)
    matched.export(SimpleNamespace(base=args.base,out=root,export=standalone))
    tok=tokenizer(standalone)
    model=matched.load(standalone)
    print('Offline replay of all test prompts',flush=True)
    replay=score_generation(model,tok,rows,16)
    write(Path('standalone-test.json'),replay)
    del model
    gc.collect()
    if matched.DEVICE=='mps':torch.mps.empty_cache()
    write(Path('standalone-retention.json'),retention(standalone,read(inp/'retention.json')))
    write(Path('standalone-lengths.json'),length_check(standalone,None,subset))
    if winner!='output':
        write(Path('output-lengths.json'),length_check(args.base,root/'output',subset))
    with (standalone/'model.safetensors').open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    (standalone/'SHA256SUMS').write_text(digest+'  model.safetensors\n')
if __name__=='__main__':main()

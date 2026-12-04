"""Lock the layer pair on teacher-free generation before reading the test set."""
import argparse
import hashlib
import importlib.metadata as metadata
import itertools
import json
import os
import re
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoTokenizer
import matched

def read(path):
    return json.loads(path.read_text())
def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)

@torch.inference_mode()
def score_generation(model, tokenizer, rows, batch_size=16):
    model.eval()
    predictions=[]
    for start in range(0,len(rows),batch_size):
        chunk=rows[start:start+batch_size]
        batch=tokenizer([r['prompt'] for r in chunk],add_special_tokens=False,padding=True,return_tensors='pt').to(model.device)
        ids=model.generate(**batch,max_new_tokens=8,do_sample=False,pad_token_id=tokenizer.eos_token_id)
        tail=ids[:,batch['input_ids'].shape[1]:]
        for r,tokens,completion in zip(chunk,tail.tolist(),tokenizer.batch_decode(tail,skip_special_tokens=True)):
            hit=bool(re.search(r'(?<!\w)'+re.escape(r['answer'])+r'(?!\w)',completion,re.I))
            first=len(r['answer_ids'])==1 and tokens[0]==r['answer_ids'][0]
            predictions.append(dict(subject=r['subject'],reference=r['answer'],completion=completion,match=hit,first=first,tokens=tokens))
    return dict(n=len(rows),correct=sum(r['match'] for r in predictions),first=sum(r['first'] for r in predictions),predictions=predictions)

def evaluate(args,arm,rows,split):
    dest=args.out/(arm+'-'+split+'.json')
    if dest.exists():return read(dest)
    tokenizer=AutoTokenizer.from_pretrained(str(args.base),local_files_only=True,padding_side='left')
    tokenizer.pad_token=tokenizer.eos_token
    model=matched.load(args.base)
    if arm!='baseline':
        model=PeftModel.from_pretrained(model,str(args.out/arm))
    result=score_generation(model,tokenizer,rows)
    write(dest,result)
    print(split,arm,result['correct'],result['first'],flush=True)
    del model
    matched.reset()
    return result

def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    layers=(5,9,13)
    aligned=[f'd{d}-r{r}' for d,r in itertools.product(layers,repeat=2)]
    arms=['baseline','output',*aligned]
    validation=read(args.inputs/'validation.json')
    rank={}
    for arm in arms:
        if arm!='baseline' and not (args.out/arm/'history.json').exists():
            matched.train(args,arm)
        res=evaluate(args,arm,validation,'validation')
        rank[arm]=(res['correct'],res['first'])
    best=max(aligned,key=rank.get)
    winner=max(arms,key=rank.get)
    choice=dict(winner=winner,best_pair=best,rank=rank)
    write(args.out/'choice.json',choice)
    print('Locked validation choice',choice,flush=True)
    rows=read(args.inputs/'test.json')
    for arm in dict.fromkeys(['baseline','output',best,'d9-r5']):
        evaluate(args,arm,rows,'test')
    write(args.out/'environment.json',{k:metadata.version(k) for k in ['torch','peft','transformers','numpy']})
    print('Test finished',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('base','inputs','out'):parser.add_argument('--'+key,type=Path,default=Path(key))
    main(parser.parse_args())

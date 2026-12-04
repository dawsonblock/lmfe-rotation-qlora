"""Fit matched LoRA students, select on validation and evaluate offline."""
import argparse
import gc
import json
import random
import shutil
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 53179
EPOCHS = 4
BATCH = 8
LR = 0.00012
HIDDEN_WEIGHT = 6.0
ARMS = ('output', 'aligned')
DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
DTYPE = torch.float32 if DEVICE == 'cpu' else torch.float16

def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

def read(path):
    return json.loads(path.read_text())

def load(path):
    return AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,torch_dtype=DTYPE,attn_implementation='sdpa').to(DEVICE)

def reset():
    gc.collect()
    if DEVICE=='cuda':
        torch.cuda.empty_cache()

def inputs(rows):
    longest = max(len(r['ids']) for r in rows)
    ids, masks, subjects = [], [], []
    for r in rows:
        pad = longest - len(r['ids'])
        ids.append(r['ids']+[151643]*pad)
        masks.append([1]*len(r['ids'])+[0]*pad)
        subjects.append(r['pos'])
    tensor = lambda a: torch.tensor(a,device=DEVICE,dtype=torch.long)
    mask = tensor(masks)
    return dict(input_ids=tensor(ids), attention_mask=mask, position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False),tensor(subjects),tensor([r['target'] for r in rows])

def next_logits(model, kw):
    base=model.get_base_model() if isinstance(model,PeftModel) else model
    states=base.model(**kw).last_hidden_state
    lengths=kw['attention_mask'].sum(1)-1
    return base.lm_head(states[torch.arange(len(lengths),device=DEVICE),lengths]).float()

def train(args,arm):
    torch.manual_seed(SEED)
    base=load(args.base)
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
    model=get_peft_model(base,config)
    model.print_trainable_parameters()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=0.01)
    trainrows=read(args.inputs/'train.json')
    history=[]
    if arm!='output':
        hidden=torch.from_numpy(np.load(args.inputs/(arm+'.npy'))).to(DEVICE).float()
    folder=args.out/arm
    folder.mkdir(exist_ok=True)
    for epoch in range(1,EPOCHS+1):
        model.train()
        order=list(range(len(trainrows)))
        random.Random(SEED+epoch).shuffle(order)
        sums=[]
        for start in range(0,len(order),BATCH):
            ix=order[start:start+BATCH]
            kw,pos,target=inputs([trainrows[i] for i in ix])
            captured=[]
            if arm!='output':
                def capture(module,arguments,output):
                    h=output[0] if isinstance(output,tuple) else output
                    captured.append(h[torch.arange(len(ix),device=DEVICE),pos].float())
                hook=base.model.layers[int(arm.split('-r')[1])].register_forward_hook(capture)
            try:
                logits=next_logits(model,kw)
            finally:
                if arm!='output':hook.remove()
            ce=F.cross_entropy(logits,target)
            loss=ce
            if arm!='output':
                loss=ce+HIDDEN_WEIGHT*(1-F.cosine_similarity(captured[0],hidden[ix],dim=1).mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            sums.append(loss.detach().item())
        history.append(dict(epoch=epoch,mean_training_loss=float(np.mean(sums))))
        print(arm,history[-1],flush=True)
    model.save_pretrained(folder)
    write(folder/'history.json',history)
    del model,base,optimizer
    reset()

def export(args):
    winner=read(args.out/'choice.json')['winner']
    # Merge on CPU in float32 and round once to float16 for distribution.
    base=AutoModelForCausalLM.from_pretrained(str(args.base),local_files_only=True,torch_dtype=torch.float32)
    if winner!='baseline':
        base=PeftModel.from_pretrained(base,str(args.out/winner)).merge_and_unload(safe_merge=True)
    base.half().save_pretrained(args.export,safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.base),local_files_only=True).save_pretrained(args.export)
    if (args.base/'LICENSE').exists():shutil.copy(args.base/'LICENSE',args.export/'LICENSE')

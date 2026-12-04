"""Mine verified corrections, train without a teacher, lock selection, then test."""
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from importlib.metadata import version
import torch
import torch.nn.functional as F
from peft import LoraConfig,PeftModel,get_peft_model
from transformers import AutoModelForCausalLM
from inference import read,write,device,load,release,predict,metric,choose_gate,routed
I=Path('inputs')
O=Path('out')
O.mkdir(exist_ok=True)
M=Path('starting')
SEED=932827

def wait_for(path):
    for _ in range(900):
        if Path(path).exists():return
        time.sleep(2)
    raise TimeoutError(path)

def build_start():
    wait_for('base.ready')
    if not (M/'ready').exists():
        model=AutoModelForCausalLM.from_pretrained('base',local_files_only=True,torch_dtype=torch.float32)
        model=PeftModel.from_pretrained(model,'initial-adapter').merge_and_unload(safe_merge=True)
        model.half().save_pretrained(M,safe_serialization=True)
        for p in Path('base').iterdir():
            if p.is_file() and p.name not in ('model.safetensors','config.json','generation_config.json'):shutil.copy(p,M/p.name)
        with (M/'model.safetensors').open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
        assert h==read('protocol.json')['starting_weight_sha256'],h
        write(O/'starting-checksum.json',h)
        (M/'ready').touch()
        del model
        release()

def cached(role,splits,source,examples=None,adapter=None):
    missing=[split for split in splits if not (O/f'{role}-{split}.json').exists()]
    if missing:
        teacher=role=='teacher'
        if teacher:wait_for('teacher.ready')
        m,tok=load(source,quantized=teacher)
        if adapter:m=PeftModel.from_pretrained(m,str(adapter)).eval()
        for split in missing:
            pred=predict(m,tok,read(I/(split+'.json')),examples,batch_size=12 if teacher else 16)
            write(O/f'{role}-{split}.json',pred)
            print(role,split,metric(pred),flush=True)
        del m,tok
        release()
    return {split:read(O/f'{role}-{split}.json') for split in splits}

def verified(pool,student,teacher):
    out=[]
    for r,s,t in zip(pool,student,teacher):
        assert r['subject']==s['subject']==t['subject']
        if not s['primary'] and t['primary']:out.append(r)
    return out

def training_loss(m,examples,tok):
    seqs=[]; positions=[]; labels=[]; batchidx=[]
    for i,r in enumerate(examples):
        prompt=tok.encode(r['prompt'],add_special_tokens=False)
        target=r['answer_ids']
        seqs.append(prompt+target[:-1])
        positions.extend(range(len(prompt)-1,len(prompt)+len(target)-1))
        labels.extend(target)
        batchidx.extend([i]*len(target))
    width=max(map(len,seqs))
    tens=lambda xs:torch.tensor(xs,dtype=torch.long,device=m.device)
    ids=tens([s+[tok.eos_token_id]*(width-len(s)) for s in seqs])
    mask=tens([[1]*len(s)+[0]*(width-len(s)) for s in seqs])
    base=m.get_base_model()
    states=base.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    logits=base.lm_head(states[tens(batchidx),tens(positions)]).float()
    return F.cross_entropy(logits,tens(labels))

def train(arm,rows,val):
    folder=O/arm
    if (folder/'choice.json').exists():return read(folder/'choice.json')
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model,tok=load(M)
    m=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=8e-5,weight_decay=.01)
    hist=[]
    best=None
    for epoch in range(1,4):
        m.train()
        order=list(range(len(rows)))
        random.Random(SEED+epoch).shuffle(order)
        for start in range(0,len(order),8):
            items=[rows[i] for i in order[start:start+8]]
            opt.zero_grad(set_to_none=True)
            loss=training_loss(m,items,tok)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        m.eval()
        v=predict(m,tok,val)
        score=metric(v)
        hist.append(dict(epoch=epoch,score=score))
        print(arm,'epoch',epoch,score,flush=True)
        if best is None or score>best['score']:
            best=hist[-1]
            m.save_pretrained(folder)
            write(folder/'validation.json',v)
    choice=dict(best=best,history=hist,examples=len(rows),updates_per_epoch=(len(rows)+7)//8)
    write(folder/'choice.json',choice)
    del opt,m,model
    release()
    return choice

def run():
    build_start()
    demos=read(I/'demonstrations.json')
    splits=['pool','validation']
    student=cached('starting',splits,M)
    teacher=cached('teacher',splits,'teacher',demos)
    pool=read(I/'pool.json');val=read(I/'validation.json')
    corrections=verified(pool,student['pool'],teacher['pool'])
    if not corrections:raise ValueError('No verified corrections')
    replay=read(I/'replay.json')
    rng=random.Random(SEED)
    mixed=[]
    control=[]
    for r in corrections:
        old=rng.choice(replay)
        mixed.extend([r,old])
        control.extend([rng.choice(replay),old])
    write(O/'corrections.json',corrections)
    write(O/'training-sets.json',{'tutor':mixed,'replay':control})
    print('Verified corrections',len(corrections),'of',len(pool),flush=True)
    for arm,rows in [('tutor',mixed),('replay',control)]:train(arm,rows,val)
    start_score=metric(student['validation'])
    tv=read(O/'tutor/validation.json')
    winner='tutor' if metric(tv)>start_score else 'starting'
    gates={'starting':choose_gate(student['validation'],teacher['validation']),'tutor':choose_gate(tv,teacher['validation'])}
    write(O/'selection.json',dict(winner=winner,gates=gates,validation={'starting':start_score,'tutor':metric(tv),'replay':metric(read(O/'replay/validation.json')),'teacher':metric(teacher['validation'])}))
    print('Locked',winner,{k:v['selected'] for k,v in gates.items()},flush=True)
    for role in ['starting','tutor','replay','teacher']:
        cached(role,['test'], 'teacher' if role=='teacher' else M,demos if role=='teacher' else None,O/role if role in ['tutor','replay'] else None)
    teachers=read(O/'teacher-test.json')
    fallback={}
    for role,gate in gates.items():
        st=read(O/(role+'-test.json'))
        fallback[role]=routed(st,teachers,gate['selected']['threshold'])
        fallback[role]['all_teacher']=routed(st,teachers,2.)
    write(O/'fallback-test.json',fallback)
    write(O/'environment.json',dict(gpu=torch.cuda.get_device_name(),teacher_precision='NF4 double quantization, FP16 compute',packages={k:version(k) for k in ['torch','peft','transformers','bitsandbytes']}))
    print('DONE',fallback,flush=True)
if __name__=='__main__':run()

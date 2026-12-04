"""Matched offline tutoring from the previously exported 1.5B checkpoint."""
import gc
import hashlib
import json
import random
import time
from importlib.metadata import version
from pathlib import Path
import numpy as np
from sklearn.utils.extmath import randomized_svd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OUT=Path('out')
OUT.mkdir(exist_ok=True)
BLOCK=13
SEEDS=[7141,7142,7143]
MAX_CORRECTIONS=320

def write(path,obj):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)); tmp.replace(path)

def clean():
    gc.collect(); torch.cuda.empty_cache()

def wait(path):
    for _ in range(450):
        if Path(path).exists():return
        time.sleep(2)
    raise TimeoutError(path)

def load(name):
    kwargs=dict(local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa')
    if name=='teacher':
        kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        kwargs['device_map']={'':0}
    model=AutoModelForCausalLM.from_pretrained(name,**kwargs)
    if name!='teacher':model=model.to('cuda')
    return model.eval()

def forward(model,rows,pad,mode,para=False):
    base=model.get_base_model() if hasattr(model,'get_base_model') else model
    texts=[r['paraphrase_ids' if para else 'input_ids'] for r in rows]
    width=max(map(len,texts))
    ten=lambda x:torch.tensor(x,device='cuda',dtype=torch.long)
    ids=ten([x+[pad]*(width-len(x)) for x in texts])
    mask=ten([[1]*len(x)+[0]*(width-len(x)) for x in texts])
    ix=torch.arange(len(rows),device='cuda')
    hidden=[]
    if mode!='predict':
        assert not para
        pos=ten([r['subject_pos'] for r in rows])
        def hook(module,args,out):
            h=out[0] if isinstance(out,tuple) else out
            hidden.append(h[ix,pos].float())
        handle=base.model.layers[BLOCK].register_forward_hook(hook)
    try:
        h=base.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    finally:
        if mode!='predict':handle.remove()
    logits=base.lm_head(h[ix,mask.sum(1)-1]).float() if mode!='states' else None
    return logits,hidden[0] if hidden else None

@torch.inference_mode()
def collect(model,rows,pad,mode='predict',para=False):
    preds,states=[],[]
    for i in range(0,len(rows),24):
        logits,state=forward(model,rows[i:i+24],pad,mode,para)
        if logits is not None:preds.extend(logits.argmax(-1).tolist())
        if state is not None:states.append(state.half().cpu().numpy())
    return preds,np.concatenate(states) if states else None

def alignment(donor,recipient,correction_states):
    arrays=[x.astype(np.float32) for x in [donor,recipient]]
    means=[x.mean(0) for x in arrays]
    x,y=[a-b for a,b in zip(arrays,means)]
    components=[randomized_svd(a,n_components=128,n_iter=5,random_state=863)[2] for a in (x,y)]
    dx,ry=[a@v.T for a,v in zip((x,y),components)]
    u,_,vt=np.linalg.svd(dx.T@ry,full_matrices=False)
    rot=u@vt
    scale=np.linalg.norm(ry)/np.linalg.norm(dx)
    np.savez_compressed(OUT/'rotation.npz',donor_mean=means[0],recipient_mean=means[1],
                        donor_basis=components[0],recipient_basis=components[1],rotation=rot,scale=scale)
    return means[1]+scale*((correction_states.astype(np.float32)-means[0])@components[0].T@rot@components[1])

def evaluate(m,pad,groups):
    return {key:collect(m,rows,pad,para=key=='reworded')[0] for key,rows in groups.items()}

def train(seed,arm,rows,targets,pad,groups):
    dest=OUT/f'{arm}-{seed}'
    if (dest/'evaluation.json').exists():return
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    m=get_peft_model(load('student'),LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',
                     target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    params=[p for p in m.parameters() if p.requires_grad]
    init_hash=hashlib.sha256()
    for p in params:init_hash.update(p.detach().float().cpu().numpy().tobytes())
    opt=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01)
    audit=[]
    for epoch in range(3):
        order=list(range(len(rows)))
        random.Random(seed+epoch).shuffle(order)
        m.train()
        ce_sum=0.; state_sum=0.
        for i in range(0,len(rows),16):
            idx=order[i:i+16]
            batch=[rows[j] for j in idx]
            logits,hidden=forward(m,batch,pad,'both' if arm=='aligned' else 'predict')
            ce=F.cross_entropy(logits,torch.tensor([r['target_id'] for r in batch],device='cuda'))
            loss=ce
            if arm=='aligned':
                match=(1-F.cosine_similarity(hidden,targets[idx],dim=1)).mean()
                loss=ce+6.*match
                state_sum+=match.detach().item()*len(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            ce_sum+=ce.detach().item()*len(batch)
        audit.append(dict(epoch=epoch+1,ce=ce_sum/len(rows),state_loss=state_sum/len(rows) if arm=='aligned' else None))
        print(seed,arm,audit[-1],flush=True)
    m.eval()
    m.save_pretrained(dest)
    scores=evaluate(m,pad,groups)
    write(dest/'training.json',dict(seed=seed,arm=arm,initial_adapter_sha256=init_hash.hexdigest(),history=audit,
                                   updates=3*((len(rows)+15)//16),trainable_parameters=sum(p.numel() for p in params)))
    write(dest/'evaluation.json',scores)
    print('evaluated',seed,arm,flush=True)
    del opt,params,m
    clean()

def main():
    wait('student.ready')
    info=json.loads(Path('inputs.json').read_text())
    pool,anchors=info['mining'],info['anchors']
    tok=AutoTokenizer.from_pretrained('student',local_files_only=True)
    pad=tok.eos_token_id
    student=load('student')
    sp,_=collect(student,pool,pad)
    _,recipient=collect(student,anchors,pad,'states')
    untouched=info['untouched']
    ret=info['retention_pool']
    rp,_=collect(student,ret,pad)
    retained=[r for r,p in zip(ret,rp) if r['target_id']==p]
    clean()
    del student
    clean()
    wait('teacher.ready')
    teacher=load('teacher')
    tt=AutoTokenizer.from_pretrained('teacher',local_files_only=True)
    assert all(tt.encode(r['prompt'],add_special_tokens=False)==r['input_ids'] and tt.encode(r['answer'],add_special_tokens=False)==[r['target_id']] for r in pool)
    misses=[i for i,(r,p) in enumerate(zip(pool,sp)) if r['target_id']!=p]
    tp,states=collect(teacher,[pool[i] for i in misses],pad,'both')
    eligible=[j for j,(i,p) in enumerate(zip(misses,tp)) if pool[i]['target_id']==p]
    selected=eligible[:MAX_CORRECTIONS]
    assert len(selected)>=16 and retained
    rows=[pool[misses[j]] for j in selected]
    write(OUT/'screen.json',dict(student_pool=sp,teacher_pool_indices=misses,teacher_predictions=tp,
          all_verified=len(eligible),training_source_rows=[r['source_row'] for r in rows],
          retention_pool_predictions=rp,retention_source_rows=[r['source_row'] for r in retained]))
    with np.load('anchor-donor.npz',allow_pickle=False) as z:
        targets=alignment(z['states'],recipient,states[selected])
    assert np.isfinite(targets).all()
    np.save(OUT/'training-targets.npy',targets)
    del teacher,states,recipient
    clean()
    print('teacher unloaded; verified',len(eligible),'training',len(rows),'retention',len(retained),flush=True)
    groups=dict(reworded=rows,original=rows,untouched=untouched,retention=retained)
    m=load('student')
    write(OUT/'baseline.json',evaluate(m,pad,groups))
    del m
    clean()
    targets=torch.from_numpy(targets).to('cuda')
    for seed in SEEDS:
        for arm in ['answers','aligned']:
            train(seed,arm,rows,targets,pad,groups)
    write(OUT/'environment.json',dict(versions={k:version(k) for k in ['torch','peft','transformers','scikit-learn','numpy','bitsandbytes']},
                                    gpu=torch.cuda.get_device_name(0)))
    print('COMPLETE',flush=True)

if __name__=='__main__':main()

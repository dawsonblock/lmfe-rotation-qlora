"""Matched QLoRA experiment with a trainable student-only orthogonal rotator."""
import gc,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,PeftModel
from transformers import AutoTokenizer
from base_experiment import load,forward,collect,wait,clean,write
from rotator import from_map

OUT=Path('runs');OUT.mkdir(exist_ok=True)
SEEDS=(7141,7142,7143)

def groups_and_rows():
    info=json.loads(Path('inputs.json').read_text())
    old=json.loads(Path('old-screen.json').read_text())
    idx={r['source_row']:r for r in info['mining']}
    rows=[idx[i] for i in old['training_source_rows']]
    ret={r['source_row']:r for r in info['retention_pool']}
    return rows,dict(original=rows,reworded=rows,untouched=info['untouched'],
        retention=[ret[i] for i in old['retention_source_rows']],fresh=json.loads(Path('fresh.json').read_text()))

def evaluate(model,pad,groups):
    return {name:collect(model,rows,pad,para=name=='reworded')[0] for name,rows in groups.items()}

def train(seed,arm,rows,targets,pad,groups):
    torch.manual_seed(seed)
    model=get_peft_model(prepare_model_for_kbit_training(load('student')),LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    lora=[p for p in model.parameters() if p.requires_grad]
    hasher=hashlib.sha256()
    for p in lora:hasher.update(p.detach().float().cpu().numpy().tobytes())
    component=None
    if arm!='answers':
        component=from_map('rotation.npz').to('cuda')
        hook=component.install(model)
    params=lora+([component.skew_parameters] if component else [])
    optim=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01)
    shuffled=list(range(len(rows)))
    random.Random(98127).shuffle(shuffled)
    # A fixed nonzero cyclic shift ensures a one-to-one derangement.
    shuffled=shuffled[1:]+shuffled[:1]
    lookup={a:b for a,b in zip(sorted(shuffled),shuffled)}
    if any(lookup[i]==i for i in range(len(rows))):
        shuffled=list(range(1,len(rows)))+[0]
    history=[]
    for epoch in range(3):
        order=list(range(len(rows)));random.Random(seed+epoch).shuffle(order)
        model.train()
        for start in range(0,len(rows),16):
            ix=order[start:start+16];batch=[rows[j] for j in ix]
            logits,hidden=forward(model,batch,pad,'both' if component else 'predict')
            ce=F.cross_entropy(logits,torch.tensor([r['target_id'] for r in batch],device='cuda'))
            loss=ce
            if component:
                target_indices=ix if arm=='rotation' else [shuffled[j] for j in ix]
                loss=loss+6*(1-F.cosine_similarity(hidden,targets[target_indices],dim=1)).mean()
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optim.step()
        history.append(float(loss.item()))
        print(arm,seed,'epoch',epoch+1,flush=True)
    model.eval()
    dest=OUT/f'{arm}-{seed}';dest.mkdir(exist_ok=True)
    predictions=evaluate(model,pad,groups)
    model.save_pretrained(dest)
    stats={'initial_adapter_sha256':hasher.hexdigest(),'updates':3*((len(rows)+15)//16),'history':history}
    if component:
        mat=component.matrix().detach()
        stats.update(orthogonality_error=float(torch.linalg.matrix_norm(mat.T@mat-torch.eye(len(mat),device=mat.device)).item()),
                     rotation_delta=float(torch.linalg.matrix_norm(mat-torch.eye(len(mat),device=mat.device)).item()),
                     skew_gradient_norm=float(component.skew_parameters.grad.norm().item()))
        torch.save(component.state_dict(),dest/'rotator.pt')
        hook.remove()
    write(dest/'evaluation.json',predictions);write(dest/'training.json',stats)
    del model,optim,lora,params,component
    clean()
    print('trained',arm,seed,flush=True)

def replay(seed,pad,groups):
    dest=OUT/f'rotation-{seed}'
    base=load('student')
    model=PeftModel.from_pretrained(base,str(dest)).eval()
    component=from_map('rotation.npz').to('cuda')
    component.load_state_dict(torch.load(dest/'rotator.pt',map_location='cuda',weights_only=True))
    component.eval();handle=component.install(model)
    checks={}
    expected=json.loads((dest/'evaluation.json').read_text())
    for name,rows in groups.items():
        actual=collect(model,rows[:24],pad,para=name=='reworded')[0]
        assert actual==expected[name][:len(actual)],name
        checks[name]=len(actual)
    handle.remove()
    del model,base,component
    clean()
    return checks

def main():
    wait('student.ready')
    rows,groups=groups_and_rows()
    tok=AutoTokenizer.from_pretrained('student',local_files_only=True);pad=tok.eos_token_id
    targets=torch.from_numpy(np.load('targets.npy').astype(np.float32)).to('cuda')
    assert len(rows)==len(targets)==143
    baseline=load('student')
    write(OUT/'baseline.json',evaluate(baseline,pad,groups))
    del baseline;clean()
    for seed in SEEDS:
        for arm in ('answers','rotation','shuffled'):
            train(seed,arm,rows,targets,pad,groups)
    checks={str(seed):replay(seed,pad,groups) for seed in SEEDS}
    write(OUT/'reload-check.json',checks)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()

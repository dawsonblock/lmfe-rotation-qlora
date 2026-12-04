import json,random,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig,get_peft_model
from transformers import AutoTokenizer
from experiment_base import OUT,SEEDS,load,clean,wait,collect,forward,write

@torch.inference_mode()
def swap(m,rows,values,pad):
 preds=[]
 for start in range(0,len(rows),16):
  part=rows[start:start+16]
  size=max(len(r['input_ids']) for r in part)
  shifts=[size-len(r['input_ids']) for r in part]
  ids=torch.tensor([[pad]*s+r['input_ids'] for r,s in zip(part,shifts)],device='cuda')
  mask=torch.tensor([[0]*s+[1]*len(r['input_ids']) for r,s in zip(part,shifts)],device='cuda')
  pos=torch.tensor([s+r['subject_pos'] for r,s in zip(part,shifts)],device='cuda')
  ix=torch.arange(len(part),device='cuda')
  handle=None
  if values is not None:
   v=torch.tensor(values[start:start+len(part)],device='cuda')
   def hook(mod,args,out):
    h=(out[0] if isinstance(out,tuple) else out).clone()
    h[ix,pos]=v.to(h.dtype)
    return (h,*out[1:]) if isinstance(out,tuple) else h
   handle=m.model.layers[13].register_forward_hook(hook)
  try:preds.extend(m(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1).tolist())
  finally:
   if handle:handle.remove()
 return preds

def train(seed,arm,rows,targets,pad,groups):
 torch.manual_seed(seed)
 model=get_peft_model(load('student'),LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
 params=[p for p in model.parameters() if p.requires_grad]
 h=hashlib.sha256()
 for p in params:h.update(p.detach().float().cpu().numpy().tobytes())
 optimizer=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01)
 for epoch in range(3):
  order=list(range(len(rows)));random.Random(seed+epoch).shuffle(order)
  model.train()
  for start in range(0,len(rows),8):
   ix=order[start:start+8]
   batch=[rows[i] for i in ix]
   logits,hidden=forward(model,batch,pad,'both' if arm=='aligned' else 'predict')
   loss=F.cross_entropy(logits,torch.tensor([r['target_id'] for r in batch],device='cuda'))
   if arm=='aligned':loss=loss+6*(1-F.cosine_similarity(hidden,targets[ix],dim=1)).mean()
   optimizer.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
 model.eval()
 folder=OUT/f'{arm}-{seed}';folder.mkdir(exist_ok=True);model.save_pretrained(folder)
 predictions={k:collect(model,r,pad,para=k=='train_reworded')[0] for k,r in groups.items()}
 write(folder/'evaluation.json',predictions)
 write(folder/'training.json',dict(n=len(rows),updates=3*((len(rows)+7)//8),initial_adapter_sha256=h.hexdigest()))
 print('trained',arm,seed,flush=True)
 del model,optimizer,params;clean()

def main():
 wait('student.ready');wait('teacher.ready')
 data=json.loads(Path('inputs.json').read_text())
 rows=data['intervention_fit']+data['intervention_test']
 tok=AutoTokenizer.from_pretrained('student',local_files_only=True);pad=tok.eos_token_id
 teacher=load('teacher'); tp,states=collect(teacher,rows,pad,'both')
 del teacher;clean()
 with np.load('rotation.npz') as z:
  mapped=z['recipient_mean']+z['scale']*((states.astype(np.float32)-z['donor_mean'])@z['donor_basis'].T@z['rotation']@z['recipient_basis'])
 assert np.isfinite(mapped).all()
 model=load('student')
 normal=swap(model,rows,None,pad)
 aligned=swap(model,rows,mapped,pad)
 order=list(range(len(rows)))
 # shuffled controls are deranged within each fixed partition
 rng=random.Random(1129)
 for a,b in [(0,96),(96,len(rows))]:
  perm=list(range(a,b));rng.shuffle(perm)
  for i in range(a,b):order[i]=perm[(i-a+1)%len(perm)] if perm[i-a]==i else perm[i-a]
 # shuffled vectors must belong to a different subject, uniqueness not needed
 assert all(i!=j for i,j in enumerate(order))
 shuffled=swap(model,rows,mapped[order],pad)
 valid=[i for i,r in enumerate(rows) if tp[i]==r['target_id'] and normal[i]!=r['target_id']]
 selected=[i for i in valid if i<96 and aligned[i]==rows[i]['target_id']]
 write(OUT/'intervention.json',dict(teacher=tp,normal=normal,aligned=aligned,shuffled=shuffled,
                                    shuffle_indices=order,valid_indices=valid,selected_indices=selected))
 np.save(OUT/'all-rotated.npy',mapped)
 print('valid',len(valid),'selected train',len(selected),'test',sum(i>=96 for i in valid),flush=True)
 # Balanced and shuffled comparison for eligible misses, independent of training subset.
 selected_rows=[rows[i] for i in selected]
 if not selected_rows:write(OUT/'status.json',{'reason':'no intervention successes','training_completed':False});print('COMPLETE',flush=True);return
 held=[rows[i] for i in valid if i>=96]
 groups={'train_original':selected_rows,'train_reworded':selected_rows,'heldout_original':held,
         'heldout_reworded':held,'fresh':data['fresh']}
 baseline={k:collect(model,v,pad,para='reworded' in k)[0] for k,v in groups.items()}
 write(OUT/'baseline.json',baseline)
 del model;clean()
 targets=torch.from_numpy(mapped[selected]).to('cuda')
 for seed in SEEDS:
  for arm in ['answers','aligned']:train(seed,arm,selected_rows,targets,pad,groups)
 write(OUT/'status.json',{'training_completed':True})
 print('COMPLETE',flush=True)
if __name__=='__main__':main()

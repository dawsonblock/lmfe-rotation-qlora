import json,random
from pathlib import Path
import torch
import torch.nn.functional as F
from peft import LoraConfig,get_peft_model
from transformers import AutoTokenizer
from base_experiment import load,forward,evaluate,clean,wait,write,OUT,SEEDS

def main():
 wait('student.ready')
 inputs=json.loads(Path('inputs.json').read_text())
 corrections=inputs['corrections']
 replay=inputs['replay']
 groups=inputs['groups']
 pad=AutoTokenizer.from_pretrained('student',local_files_only=True).eos_token_id
 for seed in SEEDS:
  torch.manual_seed(seed)
  m=get_peft_model(load('student'),LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
  params=[p for p in m.parameters() if p.requires_grad]
  opt=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01)
  logs=[]
  for epoch in range(3):
   a=list(range(len(corrections))); b=list(range(len(replay)))
   random.Random(seed+epoch).shuffle(a); random.Random(seed+epoch+200).shuffle(b)
   m.train()
   for start in range(0,len(a),16):
    batch=[corrections[i] for i in a[start:start+16]]+[replay[i] for i in b[start:start+16]]
    logits,_=forward(m,batch,pad,'predict')
    loss=F.cross_entropy(logits,torch.tensor([r['target_id'] for r in batch],device='cuda'))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True); opt.step()
   logs.append(loss.item())
   print(seed,'epoch',epoch+1,'loss',logs[-1],flush=True)
  m.eval()
  dest=OUT/f'replay-{seed}';dest.mkdir(exist_ok=True)
  m.save_pretrained(dest)
  write(dest/'evaluation.json',evaluate(m,pad,groups))
  write(dest/'training.json',dict(seed=seed,updates=27,epochs=3,batch='up to 16 corrections and 16 replay',loss=logs))
  del m,opt,params
  clean()
  print('evaluated',seed,flush=True)
 print('COMPLETE',flush=True)
if __name__=='__main__':main()

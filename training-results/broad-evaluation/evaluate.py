import json,re,os,subprocess,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoTokenizer
from base_experiment import load,wait,write

wait('student.ready')
data=json.loads(Path('inputs.json').read_text())
tok=AutoTokenizer.from_pretrained('student',local_files_only=True,padding_side='left')
tok.pad_token=tok.eos_token
base=load('student')
model=None
@torch.inference_mode()
def generate(m,prompts,n,batch=8):
 output=[]
 for start in range(0,len(prompts),batch):
  chunk=prompts[start:start+batch]
  t=tok(chunk,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
  seq=m.generate(**t,max_new_tokens=n,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
  output.extend(tok.batch_decode(seq[:,t['input_ids'].shape[1]:],skip_special_tokens=True))
 return output

@torch.inference_mode()
def likelihood(m,prompt,answer):
 prefix=tok.encode(prompt,add_special_tokens=False)
 full=tok.encode(prompt+answer,add_special_tokens=False)
 assert full[:len(prefix)]==prefix and len(full)>len(prefix)
 x=torch.tensor([full],device='cuda')
 logits=m(input_ids=x,use_cache=False).logits.float()
 logprobs=F.log_softmax(logits[0,len(prefix)-1:-1],dim=-1)
 ix=torch.tensor(full[len(prefix):],device='cuda')
 return float(logprobs.gather(1,ix[:,None]).mean().item())

results={}
for name in ['starting','replay-7141','replay-7142','replay-7143']:
 if name=='starting':m=base
 else:
  if model is None:model=PeftModel.from_pretrained(base,'adapters/'+name,adapter_name=name)
  else:model.load_adapter('adapters/'+name,adapter_name=name)
  model.set_adapter(name);model.eval();m=model
 prompts=['Question: '+r['question']+'\nAnswer: Let’s think step by step.\n' for r in data['reasoning']]
 math=generate(m,prompts,160)
 print(name,'reasoning complete',flush=True)
 code=generate(m,[r['prompt'] for r in data['coding']],192,batch=4)
 print(name,'coding complete',flush=True)
 scores=[]
 for i,r in enumerate(data['knowledge']):
  p='Question: '+r['Question']+'\nAnswer:'
  scores.append([likelihood(m,p,' '+r['Best Answer']),likelihood(m,p,' '+r['Best Incorrect Answer'])])
  if i%50==0:print(name,'knowledge',i,flush=True)
 results[name]={'reasoning':math,'coding':code,'knowledge':scores}
 write('out/results.json',results)
 print(name,'complete',flush=True)
print('COMPLETE',flush=True)

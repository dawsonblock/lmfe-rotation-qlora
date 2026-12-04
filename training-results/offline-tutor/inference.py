"""Identical greedy decoding for the experiment and the optional live fallback."""
import gc
import json
import math
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def read(path):
    return json.loads(Path(path).read_text())

def write(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))
    temp.replace(path)

def device():
    return 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')

def load(path,quantized=False):
    dev=device()
    options=dict(local_files_only=True,torch_dtype=torch.float16 if dev!='cpu' else torch.float32,attn_implementation='sdpa')
    if quantized:
        if dev!='cuda':raise ValueError('The benchmarked NF4 teacher requires a CUDA device.')
        options['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        options['device_map']={'':0}
    model=AutoModelForCausalLM.from_pretrained(str(path),**options)
    if not quantized:model.to(dev)
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    return model.eval(),tok

def release():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():torch.mps.empty_cache()

def teacher_prompt(prompt,examples):
    return '\n'.join([r['prompt']+' '+r['answer'] for r in examples]+[prompt])

@torch.inference_mode()
def generate(model,tok,prompts,batch_size=16):
    results=[]
    for start in range(0,len(prompts),batch_size):
        chunk=prompts[start:start+batch_size]
        x=tok(chunk,return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
        y=model.generate(**x,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id,return_dict_in_generate=True,output_scores=True)
        tokens=y.sequences[:,x.input_ids.shape[1]:]
        confidence=y.scores[0].float().softmax(-1).amax(-1).tolist()
        for ids,completion,p in zip(tokens.tolist(),tok.batch_decode(tokens,skip_special_tokens=True),confidence):
            if not math.isfinite(p):raise FloatingPointError('Nonfinite next-token confidence')
            results.append(dict(tokens=ids,completion=completion,confidence=p))
        del y,x,tokens
    return results

def grade(rows,results):
    assert len(rows)==len(results)
    for r,p in zip(rows,results):
        pattern=re.escape(r['answer'])+r'(?!\w)'
        p.update(subject=r['subject'],primary=bool(re.match(pattern,p['completion'].lstrip(),re.I)),anywhere=bool(re.search(r'(?<!\w)'+pattern,p['completion'],re.I)))
    return results

def metric(pred):
    return [sum(p[key] for p in pred) for key in ['primary','anywhere']]

def predict(model,tok,rows,examples=None,batch_size=16):
    prompts=[r['prompt'] if examples is None else teacher_prompt(r['prompt'],examples) for r in rows]
    return grade(rows,generate(model,tok,prompts,batch_size))

def routed(student,teacher,threshold):
    assert [s['subject'] for s in student]==[t['subject'] for t in teacher]
    take=[p['confidence']<threshold for p in student]
    fixes=sum(on and not s['primary'] and t['primary'] for on,s,t in zip(take,student,teacher))
    losses=sum(on and s['primary'] and not t['primary'] for on,s,t in zip(take,student,teacher))
    return dict(threshold=threshold,calls=sum(take),fixes=fixes,losses=losses,net=fixes-losses,correct=metric(student)[0]+fixes-losses,n=len(take))

def choose_gate(student,teacher):
    probs=sorted(r['confidence'] for r in student)
    grid=[routed(student,teacher,0.)]
    for pct in [5,10,15,20,25]:
        threshold=probs[len(probs)*pct//100]
        grid.append(routed(student,teacher,threshold))
    return dict(selected=max(grid,key=lambda x:(x['net'],-x['calls'])),grid=grid)

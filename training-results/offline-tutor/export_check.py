"""Build a separate candidate checkpoint and verify inference from local weights."""
import hashlib
import random
import shutil
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
from inference import read,write,load,release,predict,metric
root=Path(__file__).resolve().parent
prior=root.parent/'layer-search/standalone-model'
candidate=root/'tutored-model'
def export():
    with (prior/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==read(root/'out/starting-checksum.json')
    base=AutoModelForCausalLM.from_pretrained(str(prior),torch_dtype=torch.float32,local_files_only=True)
    model=PeftModel.from_pretrained(base,str(root/'out/tutor')).merge_and_unload(safe_merge=True)
    model.half().save_pretrained(candidate,safe_serialization=True)
    for p in prior.iterdir():
        if p.is_file() and p.name not in ['README.md','model.safetensors','config.json','generation_config.json','SHA256SUMS']:
            shutil.copy(p,candidate/p.name)
    with (candidate/'model.safetensors').open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    (candidate/'SHA256SUMS').write_text(sha+'  model.safetensors\n')
    print('Candidate exported',sha,flush=True)

@torch.inference_mode()
def retention(m,rows,pad):
    preds=[]
    for start in range(0,len(rows),8):
        chunk=rows[start:start+8]
        width=max(len(r['ids']) for r in chunk)
        ids=torch.tensor([r['ids']+[pad]*(width-len(r['ids'])) for r in chunk],device=m.device)
        mask=torch.tensor([[1]*len(r['ids'])+[0]*(width-len(r['ids'])) for r in chunk],device=m.device)
        hidden=m.model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False).last_hidden_state
        logits=m.lm_head(hidden[torch.arange(len(chunk),device=m.device),mask.sum(1)-1]).float()
        for v,r in zip(logits,chunk):
            preds.append(r['choices'][int(v[r['choices']].argmax().item())])
    return dict(correct=sum(p==r['target'] for p,r in zip(preds,rows)),n=len(rows),predictions=preds)

def main():
    export()
    release()
    reference=read(root/'inputs/test.json')
    m,tok=load(candidate)
    p=predict(m,tok,reference, batch_size=16)
    write(root/'local-tutor-test.json',p)
    print('Local test',metric(p),flush=True)
    corrections=read(root/'out/corrections.json')
    rng=random.Random(15413)
    rng.shuffle(corrections)
    subset=corrections[:256]
    p=predict(m,tok,subset,batch_size=16)
    write(root/'local-practiced.json',p)
    print('Practiced',metric(p),len(p),flush=True)
    arc=read(root/'inputs/retention.json')
    cont=retention(m,arc,tok.eos_token_id)
    del m,tok
    release()
    m,tok=load(prior)
    orig=retention(m,arc,tok.eos_token_id)
    write(root/'retention.json',{'starting':orig,'tutor':cont})
    choice=read(root/'out/selection.json')
    winner=choice['winner']
    write(root/'policy.json',dict(validation_choice=winner,threshold=choice['gates'][winner]['selected']['threshold'],demonstrations=read(root/'inputs/demonstrations.json'),teacher_revision=read(root/'protocol.json')['teacher_revision'],max_new_tokens=8,teacher_quantization='NF4 double quant, FP16 compute',student_directory='tutored-model' if winner=='tutor' else '../layer-search/standalone-model'))
if __name__=='__main__':main()

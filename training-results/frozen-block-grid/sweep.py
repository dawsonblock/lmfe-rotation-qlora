"""Frozen live swaps at every decoder-block pair; no optimizer or weight updates."""
import gc
import json
import hashlib
import time
from pathlib import Path
from importlib.metadata import version
import numpy as np
from scipy.linalg import svd
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig

OUT=Path('out')
CACHE=Path('cache')
OUT.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)
LAYERS=list(range(28))
OLD={5,9,13}
SEED=72831
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False))
    temp.replace(path)
def log(*args):print(*args,flush=True)
def free():gc.collect();torch.cuda.empty_cache()
def model(which):
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    m=AutoModelForCausalLM.from_pretrained(which,local_files_only=True,quantization_config=q,device_map={'':0},torch_dtype=torch.float16).eval()
    m.requires_grad_(False)
    assert len(m.model.layers)==28 and not any(p.requires_grad for p in m.parameters())
    return m
def encode(which,rows):
    tok=AutoTokenizer.from_pretrained(which,local_files_only=True,use_fast=True)
    enc=[]
    for r in rows:
        s=r['subject'];p=r['prompt'];end=p.index(s)+len(s.rstrip())
        x=tok(p,return_offsets_mapping=True,add_special_tokens=False)
        pos=[i for i,(a,b) in enumerate(x.offset_mapping) if a<end<=b]
        ans=tok.encode(r['answer'],add_special_tokens=False)
        assert len(pos)==1 and len(ans)==1 and tok.encode(p+r['answer'],add_special_tokens=False)==x.input_ids+ans
        enc.append((x.input_ids,pos[0],ans[0]))
    return enc,tok.eos_token_id
def batch(items,pad):
    width=max(len(x[0]) for x in items)
    pads=[width-len(i[0]) for i in items]
    ids=torch.tensor([[pad]*n+x[0] for n,x in zip(pads,items)],device='cuda')
    mask=torch.tensor([[0]*n+[1]*len(x[0]) for n,x in zip(pads,items)],device='cuda')
    pos=torch.tensor([n+x[1] for n,x in zip(pads,items)],device='cuda')
    return dict(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1),pos
def get_h(out):return out[0] if isinstance(out,tuple) else out
def capture(which,m,rows,layers,key):
    store=CACHE/(key+'-'+which+'.npz')
    enc,pad=encode(which,rows)
    if store.exists():
        with np.load(store) as z:
            assert z['layers'].tolist()==layers
            return z['states'],z['pred'],enc,pad
    states=np.empty((len(rows),len(layers),m.config.hidden_size),np.float16)
    preds=[]
    for start in range(0,len(rows),12):
        sub=enc[start:start+12]
        kw,positions=batch(sub,pad)
        indices=torch.arange(len(sub),device='cuda')
        hs=[]
        def hook(mod,args,out):hs.append(get_h(out)[indices,positions])
        handles=[m.model.layers[i].register_forward_hook(hook) for i in layers]
        try:pred=m(**kw).logits[:,-1].argmax(-1)
        finally:
            for h in handles:h.remove()
        states[start:start+len(sub)]=torch.stack(hs,dim=1).half().cpu().numpy()
        preds.extend(pred.tolist())
    preds=np.array(preds)
    np.savez(store,states=states,pred=preds,layers=layers)
    log('captured',which,key,len(rows),len(layers))
    return states,preds,enc,pad
def basis(mat,ix):
    X=mat[ix].astype(np.float32)
    center=X.mean(0)
    X-=center
    _,_,vt=svd(X,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    basis=vt[:min(len(ix)-1,228)].T.copy()
    return center,basis,X@basis
def make_map(d,r,mode):
    dm,dv,dx=d;rm,rv,rx=r
    rng=np.random.default_rng(SEED)
    if mode=='random':
        u,v=np.linalg.qr(rng.normal(size=(dx.shape[1],dx.shape[1])))
        rot=(u*np.sign(np.diag(v))).astype(np.float32)
    else:
        x=dx[rng.permutation(len(dx))] if mode=='shuffled' else dx
        u,_,vh=svd(x.T@rx,full_matrices=False,check_finite=False)
        rot=u@vh
    return dict(dm=dm,dv=dv,rot=rot,rv=rv,rm=rm,scale=np.float32(np.linalg.norm(rx)/np.linalg.norm(dx)))
def transform(m,x):
    return m['rm']+m['scale']*((x.astype(np.float32)-m['dm'])@m['dv']@m['rot']@m['rv'].T)
def make_batches(enc,pad,pairs):
    ans=[]
    for start in range(0,len(pairs),24):
        part=pairs[start:start+24]
        kw,positions=batch([enc[b] for a,b in part],pad)
        ans.append((kw,positions,torch.arange(len(part),device='cuda'),slice(start,start+len(part))))
    return ans
def swapped(m,layer,batches,values):
    values=torch.as_tensor(values,dtype=torch.float16,device='cuda') if values is not None else None
    pred=[]
    for kw,pos,ix,sl in batches:
        handle=None
        if values is not None:
            def patch(mod,args,out):
                h=get_h(out).clone()
                h[ix,pos]=values[sl].to(h.dtype)
                return (h,*out[1:]) if isinstance(out,tuple) else h
            handle=m.model.layers[layer].register_forward_hook(patch)
        try:pred.append(m(**kw).logits[:,-1].argmax(-1))
        finally:
            if handle:handle.remove()
    return torch.cat(pred).tolist()
def score(pred,ref):return sum(p==t for p,t in zip(pred,ref))
def mutual(dp,rp,de,re):
    return [i for i,(a,b) in enumerate(zip(dp,rp)) if a==de[i][2] and b==re[i][2]]
def fresh_pairs(rows,eligible):
    groups={}
    for i in eligible:groups.setdefault(rows[i]['relation'],[]).append(i)
    pairs=[]
    for rel,group in sorted(groups.items()):
        for j,a in enumerate(group):
            for offset in range(1,len(group)):
                b=group[(j+offset)%len(group)]
                if rows[a]['answer']!=rows[b]['answer'] and rows[a]['subject'].casefold()!=rows[b]['subject'].casefold():
                    pairs.append([a,b]);break
    return pairs
def main():
    torch.set_grad_enabled(False); torch.manual_seed(SEED)
    for name in ['base','teacher']:
        for _ in range(600):
            if Path(name+'.ready').exists():break
            time.sleep(2)
        else:raise TimeoutError(name)
    old=read('fit-val.json');rows=old['rows']
    m=model('teacher')
    D,dp,de,_=capture('teacher',m,rows,LAYERS,'old')
    del m;free()
    m=model('base')
    R,rp,re,pad=capture('base',m,rows,LAYERS,'old')
    eligible=set(mutual(dp,rp,de,re))
    fit=[i for i in range(old['nfit']) if i in eligible]
    val=[p for p in old['pairs'] if all(i in eligible for i in p)]
    assert len(fit)>200 and len(val)>50
    va=np.array([a for a,b in val]);targets=[re[a][2] for a,b in val]
    batches=make_batches(re,pad,val)
    save(OUT/'fit-validation.json',dict(fit=fit,val=val,targets=targets,donor_predictions=dp.tolist(),recipient_predictions=rp.tolist()))
    db=[basis(D[:,i],fit) for i in LAYERS];rb=[basis(R[:,i],fit) for i in LAYERS]
    grid=[]
    for di in LAYERS:
        path=OUT/f'validation-d{di:02d}.json'
        if path.exists():line=read(path)
        else:
            line=[]
            for ri in LAYERS:
                mp=make_map(db[di],rb[ri],'aligned')
                pred=swapped(m,ri,batches,transform(mp,D[va,di]))
                line.append(dict(donor=di,recipient=ri,correct=score(pred,targets),n=len(val),predictions=pred))
            save(path,line)
        grid.extend(line)
        best=max(line,key=lambda row:row['correct'])
        log('validation donor',di,'best recipient',best['recipient'],'correct',best['correct'],'of',len(val))
    select=lambda v:max(v,key=lambda row:(row['correct'],-row['donor'],-row['recipient']))
    best=select(grid)
    unseen=select([g for g in grid if g['donor'] not in OLD and g['recipient'] not in OLD])
    roles={k:list(v) for k,v in [('selected',(best['donor'],best['recipient'])),('new_blocks',(unseen['donor'],unseen['recipient'])),('previous',(9,5))]}
    save(OUT/'selection.json',roles)
    log('LOCKED',roles)
    del m,batches;free()
    fresh=read('fresh.json')
    combos=list(dict.fromkeys(tuple(v) for v in roles.values()))
    ds=sorted({d for d,r in combos});rs=sorted({r for d,r in combos})
    m=model('teacher')
    TD,tdp,tde,_=capture('teacher',m,fresh,ds,'fresh')
    del m;free()
    m=model('base')
    TR,trp,tre,pad=capture('base',m,fresh,rs,'fresh')
    elig=mutual(tdp,trp,tde,tre)
    pairs=fresh_pairs(fresh,elig)
    assert len(pairs)>=30
    a=np.array([x for x,y in pairs]);b=np.array([y for x,y in pairs])
    goals=[tre[i][2] for i in a]
    save(OUT/'fresh-screening.json',dict(donor=tdp.tolist(),recipient=trp.tolist(),targets=[e[2] for e in tre],mutual=elig,pairs=pairs))
    batches=make_batches(tre,pad,pairs)
    result={}
    for d,r in combos:
        key=f'd{d}-r{r}'
        counts={}
        for mode in ('aligned','shuffled','random','self','no_swap','identity'):
            if mode=='no_swap':vals=None
            elif mode in ('self','identity'):vals=TR[a if mode=='self' else b,rs.index(r)]
            else:
                mp=make_map(db[d],rb[r],mode)
                if mode=='aligned':np.savez_compressed(OUT/(key+'-map.npz'),**mp)
                vals=transform(mp,TD[a,ds.index(d)])
            pred=swapped(m,r,batches,vals)
            counts[mode]=dict(correct=score(pred,goals),n=len(goals),predictions=pred)
        result[key]=counts
        log('test',key,{k:v['correct'] for k,v in counts.items()},len(pairs))
    save(OUT/'test.json',result)
    save(OUT/'environment.json',dict(gpu=torch.cuda.get_device_name(),frozen=True,models=read('protocol.json')['models'],packages={k:version(k) for k in ['numpy','torch','transformers','bitsandbytes','scipy']}))
    log('FINISHED')
if __name__=='__main__':main()

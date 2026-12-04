"""Independent held-out replay and six fixed block probes selected before grid scoring."""
import time
from pathlib import Path
import numpy as np
import torch
import sweep as S
PROBES=[(1,1),(3,7),(13,13),(17,9),(21,21),(27,27)]
def main():
    torch.set_grad_enabled(False)
    torch.manual_seed(S.SEED)
    while not Path('manifest.json').exists():time.sleep(3)
    roles=S.read('out/selection.json')
    combos=list(dict.fromkeys([tuple(v) for v in roles.values()]+PROBES))
    selected={tuple(v) for v in roles.values()}
    ds=sorted({d for d,r in combos});rs=sorted({r for d,r in combos})
    scr=S.read('out/fresh-screening.json')
    full=S.read('fresh.json')
    use=sorted({i for pair in scr['pairs'] for i in pair})
    loc={a:i for i,a in enumerate(use)}
    rows=[full[i] for i in use]
    pairs=[(loc[a],loc[b]) for a,b in scr['pairs']]
    a=np.asarray([i for i,j in pairs]);b=np.asarray([j for i,j in pairs])
    m=S.model('teacher')
    D,dp,de,_=S.capture('teacher',m,rows,ds,'probe')
    del m;S.free()
    m=S.model('base')
    R,rp,re,pad=S.capture('base',m,rows,rs,'probe')
    fit=S.read('out/fit-validation.json')['fit']
    with np.load('cache/old-teacher.npz') as z:
        states=z['states'];db={d:S.basis(states[:,d],fit) for d in ds}
    with np.load('cache/old-base.npz') as z:
        states=z['states'];rb={r:S.basis(states[:,r],fit) for r in rs}
    batches=S.make_batches(re,pad,pairs)
    targets=[re[i][2] for i in a]
    summary={}
    for d,r in combos:
        key=f'd{d}-r{r}';modes={}
        for mode in ('aligned','shuffled','self','no_swap'):
            if mode=='no_swap':values=None
            elif mode=='self':values=R[a,rs.index(r)]
            else:
                if mode=='aligned' and (d,r) in selected:
                    with np.load(S.OUT/(key+'-map.npz')) as z:mp=dict(z)
                else:mp=S.make_map(db[d],rb[r],mode)
                values=S.transform(mp,D[a,ds.index(d)])
            pred=S.swapped(m,r,batches,values)
            modes[mode]={'correct':S.score(pred,targets),'n':len(targets),'predictions':pred}
        summary[key]=modes
        S.log('fresh probe',key,{k:v['correct'] for k,v in modes.items()})
    S.save('block-probes.json',dict(fixed_probes=PROBES,test=summary,indices=use,donor_predictions=dp.tolist(),recipient_predictions=rp.tolist(),targets=targets))
if __name__=='__main__':main()

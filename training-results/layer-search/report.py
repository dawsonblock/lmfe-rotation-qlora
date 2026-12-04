"""Compute paired differences directly from the saved validation and test predictions."""
import hashlib
import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binomtest

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text())
def write(name,data):
    (root/name).write_text(json.dumps(data,indent=2)+'\n')
def subject(value):return ' '.join(value.casefold().split())
def paired(a,b):
    n=len(a)
    v=np.array(a,dtype=int)-np.array(b,dtype=int)
    gains=int((v>0).sum())
    losses=int((v<0).sum())
    return dict(n=n,gains=gains,losses=losses,net=gains-losses,exact_p=binomtest(gains,gains+losses,.5).pvalue if gains+losses else 1.)

def main():
    choice=read('out/choice.json')
    pair=choice['best_pair']
    winner=choice['winner']
    rows=read('inputs/test.json')
    val=read('inputs/validation.json')
    train=read('inputs/train.json')
    ids=lambda batch:{subject(r['subject']) for r in batch}
    assert len(ids(rows))==1024 and len(ids(val))==512
    assert not ((ids(rows)&ids(val)) or (ids(rows)&ids(train)) or (ids(val)&ids(train)))
    assert set(Counter(r['relation'] for r in rows).values())=={64}
    arms=list(dict.fromkeys(['baseline','output','d9-r5',pair,winner,'standalone']))
    predictions={}
    for arm in arms:
        report=read('standalone-test.json' if arm=='standalone' else f'out/{arm}-test.json')
        pred=report['predictions']
        assert len(pred)==len(rows) and [p['subject'] for p in pred]==[r['subject'] for r in rows]
        assert sum(p['match'] for p in pred)==report['correct']
        predictions[arm]=pred
    scores={name:[r['match'] for r in pred] for name,pred in predictions.items()}
    compared={}
    for a,b in [(pair,'output'),(pair,'d9-r5'),('standalone','baseline'),('output','baseline')]:
        compared[a+' vs '+b]=paired(scores[a],scores[b])
    lengths={}
    for m in ('standalone','baseline','output'):
        f='standalone' if m=='output' and winner=='output' else m
        lengths[m]=read(f+'-lengths.json')['counts']
    valrank={arm:read(f'out/{arm}-validation.json')['correct'] for arm in choice['rank']}
    assert valrank=={k:v[0] for k,v in choice['rank'].items()}
    local=predictions['standalone']
    ref=predictions[winner]
    run=dict(validation_n=len(val),test_n=len(rows),selected_layer_pair=pair,deployment_choice=winner,validation_correct=valrank,test_correct={k:sum(v) for k,v in scores.items()},paired_comparisons=compared,retention_correct={k:read(k+'-retention.json')['correct'] for k in ['baseline','standalone']},retention_n=128,length_subset_n=256,length_sensitivity=lengths,standalone_replay=dict(completion_matches=sum(a['completion']==b['completion'] for a,b in zip(local,ref)),score_matches=sum(a['match']==b['match'] for a,b in zip(local,ref))),standalone_sha256=(root/'standalone-model/SHA256SUMS').read_text().split()[0])
    multi=[i for i,r in enumerate(rows) if len(r['answer_ids'])>1]
    run['multi_token_reference']={'n':len(multi),'correct':{k:sum(v[i] for i in multi) for k,v in scores.items()}}
    run['test_answer_starts_completion']={arm:sum(bool(re.match(re.escape(p['reference'])+r'(?!\w)',p['completion'].lstrip(),re.I)) for p in pred) for arm,pred in predictions.items()}
    write('summary.json',run)
    print(json.dumps(run,indent=2))
if __name__=='__main__':main()

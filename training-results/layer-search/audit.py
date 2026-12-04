"""Rescore saved completions and verify all splits, training histories and selection."""
import hashlib
import itertools
import json
import re
import zipfile
from pathlib import Path
from tokenizers import Tokenizer

root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def ids(rows):return {' '.join(r['subject'].casefold().split()) for r in rows}
def check():
    out=root/'out'
    new={k:read(root/'inputs'/(k+'.json')) for k in ('train','validation','test')}
    with zipfile.ZipFile(root.parent/'stanford-swap/stanford-state-swap-evidence.zip') as z:
        previous=json.loads(z.read('facts.json'))
    previous+=read(root.parent/'persistent-student/inputs/test.json')
    assert not (ids(previous)&(ids(new['validation'])|ids(new['test'])))
    assert not (ids(new['test'])&ids(new['validation']))
    tokenizer=Tokenizer.from_file(str(root/'standalone-model/tokenizer.json'))
    ranks={}
    arms=['baseline','output']+[f'd{d}-r{r}' for d,r in itertools.product((5,9,13),repeat=2)]
    config=None
    for arm in arms[1:]:
        c=read(out/arm/'adapter_config.json')
        assert c['r']==8 and set(c['target_modules'])=={'q_proj','v_proj'}
        assert config is None or c==config
        config=c
        assert [x['epoch'] for x in read(out/arm/'history.json')]==[1,2,3,4]
    datasets={'validation':[(arm,out/(arm+'-validation.json')) for arm in arms], 'test':[(p.name[:-10],p) for p in out.glob('*-test.json')]+[('standalone',root/'standalone-test.json')]}
    checked=0
    for split,files in datasets.items():
        for arm,p in files:
            res=read(p)
            rows=new[split]
            assert len(rows)==len(res['predictions'])==res['n']
            hit=first=0
            for row,pred in zip(rows,res['predictions']):
                assert row['subject']==pred['subject'] and row['answer']==pred['reference']
                assert 0<len(pred['tokens'])<=8
                completion=tokenizer.decode(pred['tokens'],skip_special_tokens=True)
                assert completion==pred['completion']
                ok=bool(re.search(r'(?<!\w)'+re.escape(row['answer'])+r'(?!\w)',completion,re.I))
                instant=row['answer_ids']==pred['tokens'][:1]
                assert ok==pred['match'] and instant==pred['first']
                hit+=int(ok)
                first+=int(instant)
            assert hit==res['correct'] and first==res['first']
            if split=='validation':ranks[arm]=(hit,first)
            checked+=len(rows)
    choice=read(out/'choice.json')
    assert max(arms,key=ranks.get)==choice['winner']
    assert max(arms[2:],key=ranks.get)==choice['best_pair']
    result=dict(verified=True,rescored_generations=checked,unique_validation_subjects=len(ids(new['validation'])),unique_test_subjects=len(ids(new['test'])),prior_subject_overlap=0,matched_adapter_configurations=10,adapter_epochs=4,selected_pair=choice['best_pair'],deployment=choice['winner'])
    (root/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':check()

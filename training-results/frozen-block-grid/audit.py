"""Verify selection, subject splits, matching and the per-swap prediction counts."""
import json
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def norm(s):return ' '.join(s.casefold().split())
def main(tokenizer_path):
    old=read(ROOT/'fit-val.json')
    val=read(ROOT/'out/fit-validation.json')
    fresh=read(ROOT/'fresh.json')
    grid=[p for d in range(28) for p in read(ROOT/'out'/f'validation-d{d:02d}.json')]
    assert {(x['donor'],x['recipient']) for x in grid}=={(d,r) for d in range(28) for r in range(28)} and len(grid)==784
    tok=Tokenizer.from_file(str(tokenizer_path))
    def targets(rows):
        ids=[tok.encode(r['answer'],add_special_tokens=False).ids for r in rows]
        assert all(len(v)==1 for v in ids)
        return [v[0] for v in ids]
    ty=targets(old['rows'])
    splits={k:{norm(old['rows'][i]['subject']) for i in indices} for k,indices in [('fit',val['fit']),('validation',{i for pair in val['val'] for i in pair})]}
    assert not (splits['fit'] & splits['validation'])
    expected=[ty[a] for a,b in val['val']]
    assert expected==val['targets']
    for i in val['fit']+[i for pair in val['val'] for i in pair]:
        assert ty[i]==val['donor_predictions'][i]==val['recipient_predictions'][i]
    for g in grid:
        assert len(g['predictions'])==g['n']==len(expected)
        assert g['correct']==sum(x==y for x,y in zip(expected,g['predictions']))
    fresh_ids={norm(r['subject']) for r in fresh}
    assert len(fresh_ids)==len(fresh)
    with zipfile.ZipFile(ROOT.parent/'stanford-swap/stanford-state-swap-evidence.zip') as z:
        used={norm(r['subject']) for r in json.loads(z.read('facts.json'))}
    for path in [ROOT.parent/'persistent-student/inputs/test.json',*sorted((ROOT.parent/'layer-search/inputs').glob('*.json')),*sorted((ROOT.parent/'offline-tutor/inputs').glob('*.json'))]:
        used.update(norm(r['subject']) for r in read(path) if 'subject' in r)
    assert not used & fresh_ids
    rank=lambda g:(g['correct'],-g['donor'],-g['recipient'])
    pick=read(ROOT/'out/selection.json')
    for k,choices in [('selected',grid),('new_blocks',[g for g in grid if not {g['donor'],g['recipient']} & {5,9,13}])]:
        best=max(choices,key=rank)
        assert pick[k]==[best['donor'],best['recipient']]
    assert pick['previous']==[9,5]
    screen=read(ROOT/'out/fresh-screening.json');ty=targets(fresh)
    assert screen['targets']==ty
    elig={i for i,(a,b) in enumerate(zip(screen['donor'],screen['recipient'])) if a==b==ty[i]}
    assert elig==set(screen['mutual'])
    pairs=screen['pairs']
    assert len({a for a,b in pairs})==len(pairs)
    assert all(a in elig and b in elig and ty[a]!=ty[b] and a!=b and fresh[a]['relation']==fresh[b]['relation'] for a,b in pairs)
    expected=[ty[a] for a,b in pairs]
    outcomes=read(ROOT/'out/test.json')
    assert set(outcomes)=={f'd{d}-r{r}' for d,r in pick.values()}
    scores={};controls={};pairwise={}
    for name,modes in outcomes.items():
        scores[name]={}
        assert set(modes)=={'no_swap','identity','random','aligned','shuffled','self'}
        for mode,v in modes.items():
            assert v['n']==len(pairs)==len(v['predictions'])
            assert v['correct']==sum(x==y for x,y in zip(expected,v['predictions']))
            scores[name][mode]=v['correct']
        controls[name]=dict(identity_same_argmax=sum(a==b for a,b in zip(modes['identity']['predictions'],modes['no_swap']['predictions'])),unchanged_recipient_answer=sum(p==ty[b] for p,(a,b) in zip(modes['no_swap']['predictions'],pairs)))
    oldkey='d9-r5'
    for name,modes in outcomes.items():
        x=modes['aligned']['predictions'];y=outcomes[oldkey]['aligned']['predictions']
        pairwise[name]=dict(gained=sum(a==t and b!=t for a,b,t in zip(x,y,expected)),lost=sum(a!=t and b==t for a,b,t in zip(x,y,expected)))
    top=sorted(grid,key=rank,reverse=True)[:12]
    result=dict(fit=len(val['fit']),rank=min(228,len(val['fit'])-1),validation=len(val['val']),test_screened=len(fresh),test_jointly_recalled=len(elig),test_pairs=len(pairs),relations_with_pairs=dict(Counter(fresh[a]['relation'] for a,b in pairs)),validated_pairs=len(grid),selection=pick,validation_scores={f'd{d}-r{r}':next(g['correct'] for g in grid if g['donor']==d and g['recipient']==r) for d,r in pick.values()},top_validation=[{k:v for k,v in g.items() if k!='predictions'} for g in top],test=scores,checks=controls,paired_vs_previous=pairwise,prior_subject_overlap=0)
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))

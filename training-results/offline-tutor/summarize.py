"""Independently audit splits, corrections, selection and paired gains."""
import json,re,zipfile
from pathlib import Path
from collections import Counter
from scipy.stats import binomtest
from inference import read,write,metric,choose_gate,routed
root=Path(__file__).resolve().parent
def norm(s):return ' '.join(s.casefold().split())
def subjects(rows):return {norm(r['subject']) for r in rows}
def compare(a,b):
    assert [r['subject'] for r in a]==[r['subject'] for r in b]
    wins=sum(x['primary'] and not y['primary'] for x,y in zip(a,b))
    losses=sum(y['primary'] and not x['primary'] for x,y in zip(a,b))
    return dict(gains=wins,losses=losses,net=wins-losses,paired_exact_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
def main():
    inp=root/'inputs';out=root/'out'
    splits={s:read(inp/(s+'.json')) for s in ['pool','validation','test']}
    allnew=set()
    for rows in splits.values():
        ids=subjects(rows)
        assert len(ids)==len(rows) and not ids&allnew
        allnew.update(ids)
    with zipfile.ZipFile(root.parent/'stanford-swap/stanford-state-swap-evidence.zip') as z:
        old=subjects(json.loads(z.read('facts.json')))
    for p in ('persistent-student/inputs/test.json','layer-search/inputs/test.json','layer-search/inputs/validation.json'):
        old.update(subjects(read(root.parent/p)))
    assert not allnew & old
    import tokenizers
    tok=tokenizers.Tokenizer.from_file(str(root/'tutored-model/tokenizer.json'))
    def audit(rows,preds):
        assert len(rows)==len(preds)
        for r,p in zip(rows,preds):
            assert r['subject']==p['subject']
            txt=tok.decode(p['tokens'],skip_special_tokens=True)
            assert txt==p['completion']
            pattern=re.escape(r['answer'])+r'(?!\w)'
            assert bool(re.match(pattern,txt.lstrip(),re.I))==p['primary']
            assert bool(re.search(r'(?<!\w)'+pattern,txt,re.I))==p['anywhere']
            assert 0<=p['confidence']<=1
    all_scores={}
    for role in ['starting','teacher','replay','tutor']:
        all_scores[role]={}
        for name,rows in splits.items():
            path=out/(role+'-'+name+'.json')
            if name=='validation' and role in ['tutor','replay']:path=out/role/'validation.json'
            if not path.exists():continue
            pred=read(path)
            audit(rows,pred)
            all_scores[role][name]=metric(pred)
    test={k:read(out/(k+'-test.json')) for k in all_scores}
    pool=read(out/'starting-pool.json')
    teacher=read(out/'teacher-pool.json')
    corr=read(out/'corrections.json')
    assert corr==[r for r,s,t in zip(splits['pool'],pool,teacher) if not s['primary'] and t['primary']]
    train=read(out/'training-sets.json')
    assert train['tutor'][::2]==corr and train['tutor'][1::2]==train['replay'][1::2]
    seen=subjects(read(inp/'replay.json'))
    assert subjects(train['replay'])<=seen and len(train['replay'])==len(train['tutor'])
    sel=read(out/'selection.json')
    win=sel['winner']
    assert win==('tutor' if all_scores['tutor']['validation']>all_scores['starting']['validation'] else 'starting')
    fallback=read(out/'fallback-test.json')
    for role in ('tutor','starting'):
        val=read(out/('starting-validation.json' if role=='starting' else 'tutor/validation.json'))
        gate=choose_gate(val,read(out/'teacher-validation.json'))
        assert gate==sel['gates'][role]
        assert all(fallback[role][k]==v for k,v in routed(test[role],test['teacher'],gate['selected']['threshold']).items())
    real=read(root/'conditional-check.json')
    idx=real['indices'];assert real['role']==win and idx==[i for i,p in enumerate(test[win]) if p['confidence']<real['threshold']]
    for arm in ('teacher','same_student'):
        p=real[arm]['predictions']
        audit([splits['test'][i] for i in idx],p)
        fixes=sum(not test[win][i]['primary'] and other['primary'] for i,other in zip(idx,p))
        losses=sum(test[win][i]['primary'] and not other['primary'] for i,other in zip(idx,p))
        v=real[arm]['stats'];assert (v['fixes'],v['losses'],v['correct'])==(fixes,losses,all_scores[win]['test'][0]+fixes-losses)
    local=read(root/'local-tutor-test.json')
    audit(splits['test'],local)
    practiced=read(root/'local-practiced.json')
    ds={r['subject']:r for r in corr}
    audit([ds[p['subject']] for p in practiced],practiced)
    ret=read(root/'retention.json')
    s=dict(n={k:len(v) for k,v in splits.items()},verified_corrections=len(corr),teacher_model='7B NF4, six fixed demonstrations',scores_primary_then_anywhere=all_scores,selection=sel['winner'],selected_tutor_epoch=read(out/'tutor/choice.json')['best']['epoch'],test_tutor_vs_start=compare(test['tutor'],test['starting']),test_tutor_vs_replay=compare(test['tutor'],test['replay']),replay_only_test_vs_start=compare(test['replay'],test['starting']),validation_gate=sel['gates'][win]['selected'],fallback_on_test=fallback,actual_conditional={k:real[k]['stats'] for k in ('teacher','same_student')},local_tutor_test=metric(local),local_vs_cloud_tutor_score_agreement=sum(a['primary']==b['primary'] for a,b in zip(local,test['tutor'])),practiced={'correct':metric(practiced),'n':len(practiced)},retention={k:{p:v[p] for p in ('correct','n')} for k,v in ret.items()},prior_subject_overlap=0)
    s['counterfactual_25pct_validation_cutoff']={}
    for role in ('starting','tutor'):
        threshold=sel['gates'][role]['grid'][-1]['threshold']
        s['counterfactual_25pct_validation_cutoff'][role]=routed(test[role],test['teacher'],threshold)
    if 'starting_check' in real:
        c=real['starting_check']
        assert c['indices']==[i for i,p in enumerate(test['starting']) if p['confidence']<sel['gates']['starting']['selected']['threshold']]
        for arm in ('teacher','same_student'):
            audit([splits['test'][i] for i in c['indices']],c[arm]['predictions'])
        s['actual_starting_conditional']={k:c[k]['stats'] for k in ('teacher','same_student')}
    write(root/'summary.json',s)
    print(json.dumps(s,indent=2))
if __name__=='__main__':main()

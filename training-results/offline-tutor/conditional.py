"""Replay routing with real second calls only on flagged test items, plus a student-only retry."""
from pathlib import Path
from peft import PeftModel
from inference import read,write,load,release,predict
def compare(original,idx,second):
    assert len(idx)==len(second)
    fixes=losses=0
    for i,p in zip(idx,second):
        s=original[i]
        assert s['subject']==p['subject']
        fixes+=int(not s['primary'] and p['primary'])
        losses+=int(s['primary'] and not p['primary'])
    return dict(calls=len(idx),fixes=fixes,losses=losses,net=fixes-losses,correct=sum(r['primary'] for r in original)+fixes-losses)
def replay(role,sel):
    st=read('out/'+role+'-test.json')
    threshold=sel['gates'][role]['selected']['threshold']
    ix=[i for i,p in enumerate(st) if p['confidence']<threshold]
    rows=read('inputs/test.json')
    flagged=[rows[i] for i in ix]
    demos=read('inputs/demonstrations.json')
    results=dict(role=role,threshold=threshold,indices=ix)
    for arm in ('teacher','same_student'):
        preds=[]
        if ix:
            teacher=arm=='teacher'
            m,t=load('teacher' if teacher else 'starting',quantized=teacher)
            if not teacher and role=='tutor':m=PeftModel.from_pretrained(m,'out/tutor').eval()
            preds=predict(m,t,flagged,demos,batch_size=12 if teacher else 16)
            del m,t
            release()
        results[arm]=dict(stats=compare(st,ix,preds),predictions=preds)
    return results

def main():
    sel=read('out/selection.json')
    results=replay(sel['winner'],sel)
    if sel['winner']!='starting':
        results['starting_check']=replay('starting',sel)
    write('conditional-check.json',results)
    print({k:v['stats'] for k,v in results.items() if k in ('teacher','same_student')})
if __name__=='__main__':main()

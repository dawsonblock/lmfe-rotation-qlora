"""Freeze independent correction-mining, validation and test pools."""
import hashlib,json,random,sys,zipfile
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
root=Path(__file__).resolve().parent
archive=root.parent/'stanford-swap'
prior=root.parent/'layer-search'
def read(p):return json.loads(p.read_text())
def norm(s):return ' '.join(s.casefold().split())
def save(name,v): (root/'inputs'/name).write_text(json.dumps(v,ensure_ascii=False,indent=2))
def main(base):
    tok=Tokenizer.from_file(str(base/'tokenizer.json'))
    with zipfile.ZipFile(archive/'stanford-state-swap-evidence.zip') as z:facts=json.loads(z.read('facts.json'))
    used={norm(r['subject']) for r in facts}
    for p in (root.parent/'persistent-student/inputs/test.json',prior/'inputs/validation.json',prior/'inputs/test.json'):
        used.update(norm(r['subject']) for r in read(p))
    groups=defaultdict(list)
    rels=sorted({r['relation'] for r in facts})
    for f in pq.read_table(archive/'counterfact-tracing.parquet').to_pylist():
        s=f['subject'].strip()
        prompt=f['prompt']
        a=f['target_true']
        rel=f['relation_id']
        if not s or norm(s) in used or rel not in rels or prompt.count(s)!=1:continue
        ids=tok.encode(prompt,add_special_tokens=False).ids
        ans=tok.encode(a,add_special_tokens=False).ids
        if not (a.strip() and 0<len(ids)<=80 and 1<=len(ans)<=8):continue
        if tok.encode(prompt+a,add_special_tokens=False).ids!=ids+ans:continue
        groups[rel].append(dict(subject=s,prompt=prompt,answer=a.strip(),answer_ids=ans,relation=rel))
    rng=random.Random(932827)
    splits={k:[] for k in ['pool','validation','test']}
    for rel in rels:
        bank=groups[rel]
        rng.shuffle(bank)
        records=[]
        for row in bank:
            key=norm(row['subject'])
            if key in used:continue
            used.add(key)
            records.append(row)
            if len(records)==256:break
        assert len(records)>=128,(rel,len(records))
        for k,chunk in [('validation',records[:32]),('test',records[32:96]),('pool',records[96:])]:splits[k].extend(chunk)
    for name,rows in splits.items():
        rng.shuffle(rows)
        save(name+'.json',rows)
        print(name,len(rows))
    old=read(prior/'inputs/train.json')
    replay=[dict(subject=r['subject'],prompt=r['prompt'],answer=r['answer'].strip(),answer_ids=[r['target']],relation=r['relation']) for r in old]
    save('replay.json',replay)
    used_answers=set()
    examples=[]
    for rel in ['P103','P176','P30','P19','P136','P449']:
        r=next(r for r in replay if r['relation']==rel and r['answer'] not in used_answers)
        used_answers.add(r['answer'])
        examples.append(r)
    save('demonstrations.json',examples)
    (root/'protocol.json').write_text(json.dumps(dict(seed=932827,teacher='Qwen/Qwen2.5-7B',teacher_revision='d149729398750b98c0af14eb82c78cfe92750796',student='Qwen/Qwen2.5-1.5B, prior layer-13 student export',student_base_revision='8faed761d45a263340a0528343f099c05c9a4323',starting_weight_sha256=(prior/'standalone-model/SHA256SUMS').read_text().split()[0],dataset_revision='c945b082ca08d0a8f3ba227fb78404a09614c36e',dataset='NeelNanda/counterfact-tracing',shots=len(examples),max_new_tokens=8,primary='greedy continuation starts with the reference after whitespace, case-insensitive with a word boundary',secondary='reference anywhere within eight greedy tokens',training='teacher-correct/student-wrong pool, train on normalized verified reference tokens, mix one prior verified label per correction, 3 epochs, checkpoints selected by validation primary, then secondary, with earliest and starting student favored on exact ties',control='same number of updates using previously verified replay examples only',fallback='first-token maximum probability; validation chooses among thresholds covering 0,5,10,15,20,25 percent of validation prompts, maximizes net fixes, then fewest calls; threshold frozen before test'),indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))

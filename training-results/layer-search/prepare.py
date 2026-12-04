"""Fit train-only maps and freeze two previously unused subject splits."""
import hashlib
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
prior = root.parent/'stanford-swap'
inputs = root/'inputs'
previous = root.parent/'persistent-student'/'inputs'
layers = (5,9,13)
def read(path):
    return json.loads(path.read_text())
def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))
def norm(value):
    return ' '.join(value.casefold().split())
def basis(samples):
    mean = samples.mean(axis=0)
    centered = samples-mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    vectors = vt[:len(samples)-1].T
    return mean, vectors, centered @ vectors

def main(tokenizer_dir):
    archive = prior/'stanford-state-swap-evidence.zip'
    with archive.open('rb') as src:
        assert hashlib.file_digest(src,'sha256').hexdigest()=='8391af402bf5b4a5570afd49b611cb2d1bdcc7ea82a37711f069af6e4cb1eb3d'
    with zipfile.ZipFile(archive) as z:
        facts=json.loads(z.read('facts.json'))
        donor=dict(np.load(io.BytesIO(z.read('donor-states.npz'))))
        student=dict(np.load(io.BytesIO(z.read('recipient-states.npz'))))
    eligible=[i for i,f in enumerate(facts) if f['split']=='train' and donor['predictions'][i]==f['tokenids']['donor']]
    fit=[i for i in eligible if student['predictions'][i]==facts[i]['tokenids']['recipient']]
    train=read(inputs/'train.json')
    assert len(fit)==229 and [f['prompt'] for f in train]==[facts[i]['prompt'] for i in eligible]
    ds=[basis(donor['states'][fit,j].astype('float32')) for j in range(3)]
    rs=[basis(student['states'][fit,j].astype('float32')) for j in range(3)]
    for j,(dm,dv,dx) in enumerate(ds):
        coords=(donor['states'][eligible,j].astype('float32')-dm)@dv
        for k,(rm,rv,rx) in enumerate(rs):
            u,_,vh=np.linalg.svd(dx.T@rx,full_matrices=False)
            targets=rm+(np.linalg.norm(rx)/np.linalg.norm(dx))*(coords@u@vh@rv.T)
            if (layers[j],layers[k])==(9,5):
                original=np.load(previous/'teacher-targets.npy')
                relative=float(np.linalg.norm(targets-original)/np.linalg.norm(targets))
                print('9-to-5 relative reconstruction difference',relative)
                assert relative < .02
                targets=original
            np.save(inputs/f'd{layers[j]}-r{layers[k]}.npy',targets.astype('float16'))
    used={norm(r['subject']) for r in facts+read(previous/'test.json')}
    rels=sorted({r['relation'] for r in facts})
    groups=defaultdict(list)
    tok=Tokenizer.from_file(str(tokenizer_dir/'tokenizer.json'))
    for f in pq.read_table(prior/'counterfact-tracing.parquet').to_pylist():
        s=f['subject'].strip()
        if not s or norm(s) in used or f['relation_id'] not in rels or f['prompt'].count(s)!=1:continue
        answer=f['target_true']
        ids=tok.encode(f['prompt'],add_special_tokens=False).ids
        target=tok.encode(answer,add_special_tokens=False).ids
        if not (0<len(ids)<=80 and 0<len(target)<=8 and answer.strip()):continue
        if tok.encode(f['prompt']+answer,add_special_tokens=False).ids!=ids+target:continue
        groups[f['relation_id']].append(dict(subject=s,prompt=f['prompt'],answer=answer.strip(),answer_ids=target,relation=f['relation_id']))
    rng=random.Random(812043)
    splits={'validation':[],'test':[]}
    for rel in rels:
        rows=groups[rel]
        rng.shuffle(rows)
        chosen=[]
        for row in rows:
            sid=norm(row['subject'])
            if sid in used:continue
            used.add(sid)
            chosen.append(row)
            if len(chosen)==96:break
        assert len(chosen)==96,rel
        splits['validation'].extend(chosen[:32])
        splits['test'].extend(chosen[32:])
    for split,rows in splits.items():
        rng.shuffle(rows)
        write(inputs/(split+'.json'),rows)
        print(split,len(rows),'multi-token references',sum(len(r['answer_ids'])>1 for r in rows))
    write(root/'protocol.json',dict(layers=layers,seed=53179,epochs=4,training_rows=len(eligible),map_fit_rows=len(fit),validation=512,test=1024,max_new_tokens=8,matched_training='same seed, 339 teacher-verified prompts and order, optimizer, updates, LoRA configuration and final-epoch checkpoint',score='case-insensitive whole reference appearing in the eight generated tokens, greedy decoding',tiebreak='higher exact first-token answer count (single-token gold only), then baseline, output, then lower donor and recipient indices',test_arms=['baseline','output','best aligned','original aligned d9-r5'],split_seed=812043,prior_map_target_relative_error=relative))
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))

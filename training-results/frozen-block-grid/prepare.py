"""Reuse the original fitting and validation facts; exclude all prior subjects from test."""
import hashlib,io,json,random,sys,zipfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'stanford-swap'
def norm(s):return ' '.join(s.casefold().split())
def read(p):return json.loads(p.read_text())
def save(name,data):(ROOT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))
def main(tokenfile):
    with zipfile.ZipFile(PRIOR/'stanford-state-swap-evidence.zip') as z:
        facts=json.loads(z.read('facts.json'))
        dp=np.load(io.BytesIO(z.read('donor-states.npz')))['predictions']
        rp=np.load(io.BytesIO(z.read('recipient-states.npz')))['predictions']
        pairs=json.loads(z.read('pairs.json'))['validation']
    fit=[i for i,f in enumerate(facts) if f['split']=='train' and dp[i]==f['tokenids']['donor'] and rp[i]==f['tokenids']['recipient']]
    vi=sorted({i for pair in pairs for i in pair})
    ix=fit+vi
    old=[]
    for i in ix:
        f=facts[i]
        old.append(dict(subject=f['subject'],prompt=f['prompt'],answer=f['answer'],relation=f['relation'],prior_index=i))
    save('fit-val.json',dict(rows=old,nfit=len(fit),pairs=[[ix.index(a),ix.index(b)] for a,b in pairs]))
    excluded={norm(f['subject']) for f in facts}
    for path in [ROOT.parent/'persistent-student/inputs/test.json',*sorted((ROOT.parent/'layer-search/inputs').glob('*.json')),*sorted((ROOT.parent/'offline-tutor/inputs').glob('*.json'))]:
        excluded.update(norm(f['subject']) for f in read(path) if 'subject' in f)
    tok=Tokenizer.from_file(str(tokenfile))
    rels={f['relation'] for f in facts}
    pqpath=PRIOR/'counterfact-tracing.parquet'
    assert hashlib.sha256(pqpath.read_bytes()).hexdigest()==read(PRIOR/'provenance.json')['dataset_sha256']
    rows=pq.read_table(pqpath).to_pylist()
    random.Random(72831).shuffle(rows)
    test=[]
    for r in rows:
        sub=r['subject'].strip(); key=norm(sub)
        if r['relation_id'] not in rels or not sub or key in excluded or r['prompt'].count(sub)!=1:continue
        ids=tok.encode(r['prompt'],add_special_tokens=False).ids
        target=tok.encode(r['target_true'],add_special_tokens=False).ids
        if not (0<len(ids)<=80 and len(target)==1 and tok.encode(r['prompt']+r['target_true'],add_special_tokens=False).ids==ids+target):continue
        excluded.add(key)
        test.append(dict(subject=sub,relation=r['relation_id'],prompt=r['prompt'],answer=r['target_true']))
    save('fresh.json',test)
    assert len(fit)==229 and len(pairs)==67 and len(test)>2000
    save('protocol.json',dict(blocks=list(range(28)),block_indexing='zero-based decoder-block output, final subject token',models=read(PRIOR/'provenance.json')['models'],dataset_sha256=read(PRIOR/'provenance.json')['dataset_sha256'],rank_limit=228,fit_candidates=len(fit),validation_pairs_before_recheck=len(pairs),fresh_screening=len(test),selection='Highest validation donor-answer count, ties to lower donor then lower recipient. Also reserve the highest validation pair with both indices outside 5, 9, 13 and the historical 9 to 5 pair.',test='Same fresh, jointly recalled subject pairs for all reserved arms. Within relation choose next cyclic different subject and answer for each donor. All legal donor pairs, without a cutoff.',controls=['shuffled fit correspondences','random orthogonal map in the same PCA subspaces','recipient self-swap','unchanged recipient'],seed=72831,precision='NF4 with double quantization and FP16 compute',score='exact greedy next token equals donor reference'))
    print('Fit',len(fit),'validation',len(pairs),'fresh',len(test))
if __name__=='__main__':main(Path(sys.argv[1]))

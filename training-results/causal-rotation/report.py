import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
read=lambda n:json.loads((root/n).read_text())
data=read('inputs.json');rows=data['intervention_fit']+data['intervention_test']
audit=read('out/intervention.json');status=read('out/status.json')
valid=audit['valid_indices'];selected=audit['selected_indices']
assert all(audit['teacher'][i]==rows[i]['target_id'] and audit['normal'][i]!=rows[i]['target_id'] for i in valid)
assert all(i<96 and audit['aligned'][i]==rows[i]['target_id'] for i in selected)
interventions={}
for name,idx in [('train_candidates',[i for i in valid if i<96]),('heldout_candidates',[i for i in valid if i>=96])]:
 interventions[name]={'n':len(idx),**{method:sum(audit[method][i]==rows[i]['target_id'] for i in idx) for method in ('normal','aligned','shuffled')}}
summary={'interventions':interventions,'training_examples':len(selected),'training_completed':status['training_completed']}
lines=['# Rotation-guided tutoring on student misses','',
       'The frozen Qwen2.5-7B teacher and previously tutored FP16 Qwen2.5-1.5B student were tested on 143 previously identified correction candidates. A seeded split reserved 96 candidates for selecting training examples and 47 for the intervention test. Only cases where the teacher still got the reference next token and the student still missed it were eligible. The frozen block-13-to-block-13 rank-128 rotation was fitted in the earlier paired study using 1,426 separate anchor subjects.','',
       'The teacher activation for the same subject was rotated and inserted into the final subject-token position. The shuffled control inserted another subject’s rotated vector from the same split. Each count asks whether the next token matches the reference.','','| Set | Eligible misses | No swap | Aligned swap | Shuffled swap |','|---|---:|---:|---:|---:|']
for n,v in interventions.items():lines.append(f"| {n} | {v['n']} | {v['normal']} | {v['aligned']} | {v['shuffled']} |")
if status['training_completed']:
 selected_rows=[rows[i] for i in selected]
 held=[rows[i] for i in valid if i>=96]
 groups={'train_original':selected_rows,'train_reworded':selected_rows,'heldout_original':held,'heldout_reworded':held,'fresh':data['fresh']}
 predictions={'baseline':read('out/baseline.json')}
 for seed in (7141,7142,7143):
  aa=read(f'out/answers-{seed}/training.json');bb=read(f'out/aligned-{seed}/training.json')
  assert aa['initial_adapter_sha256']==bb['initial_adapter_sha256'] and aa['updates']==bb['updates']
  for arm in ('answers','aligned'):predictions[f'{arm}-{seed}']=read(f'out/{arm}-{seed}/evaluation.json')
 hits={n:{k:np.array([p==r['target_id'] for p,r in zip(v[k],group,strict=True)]) for k,group in groups.items()} for n,v in predictions.items()}
 counts={n:{k:int(arr.sum()) for k,arr in h.items()} for n,h in hits.items()}
 differences={}
 for k,group in groups.items():
  if not group:continue
  d=np.mean([hits[f'aligned-{s}'][k].astype(float)-hits[f'answers-{s}'][k].astype(float) for s in (7141,7142,7143)],axis=0)
  rng=np.random.default_rng(9312);boot=np.concatenate([d[rng.integers(len(d),size=(500,len(d)))].mean(1) for _ in range(20)])
  differences[k]={'points':100*float(d.mean()),'paired_ci95':(100*np.quantile(boot,[.025,.975])).tolist()}
 summary.update(counts=counts,differences=differences,group_sizes={k:len(v) for k,v in groups.items()})
 lines+=['',f"Training used {len(selected_rows)} cases where the aligned intervention corrected the student's original answer. The comparison used the same examples and rank-8 LoRA initialization for each matched seed. The answers-only arm optimized the reference token. The aligned arm added six times the cosine distance to the rotated teacher state. Both used the FP16 student, three epochs, and no inserted activation at evaluation time.",'',
        '| Model | Taught / '+str(len(selected_rows))+' | Taught reworded / '+str(len(selected_rows))+' | Held-out / '+str(len(held))+' | Held-out reworded / '+str(len(held))+' | Fresh / '+str(len(data['fresh']))+' |','|---|---:|---:|---:|---:|---:|']
 for n,v in counts.items():lines.append('| '+' | '.join([n]+[str(v[k]) for k in groups])+' |')
 lines+=['','Differences below are aligned minus answers-only in percentage points, averaged over three seeds. Paired subject bootstrap intervals condition on those seeds.','','| Outcome | Difference | 95% interval |','|---|---:|---:|']
 for k,v in differences.items():lines.append(f"| {k} | {v['points']:+.2f} | {v['paired_ci95'][0]:+.2f} to {v['paired_ci95'][1]:+.2f} |")
else:lines+=['','No training was run because no eligible intervention corrected the student on the training candidates.']
lines+=['','The candidate prompts were previously used in tutoring experiments, and the 955-subject evaluation set was previously inspected. These results are exploratory. Correctness means exact first-token agreement. The shuffled control uses a different subject’s vector and can still share the same answer.','']
(root/'summary.json').write_text(json.dumps(summary,indent=2))
(root/'results.md').write_text('\n'.join(lines));print('\n'.join(lines))
if __name__=='__main__':pass

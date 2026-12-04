import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
data=read(root/'inputs.json')
old=root.parent/'paired-tutor/out'
base=read(old/'baseline.json')
groups=data['groups']
pred={'baseline':base}
for seed in (7141,7142,7143):
 pred['answers-'+str(seed)]=read(old/f'answers-{seed}/evaluation.json')
 pred['replay-'+str(seed)]=read(root/f'out/replay-{seed}/evaluation.json')
flags={n:{k:np.array([p==r['target_id'] for p,r in zip(vals[k],v,strict=True)]) for k,v in groups.items()} for n,vals in pred.items()}
counts={n:{k:int(a.sum()) for k,a in vals.items()} for n,vals in flags.items()}
effects={}
for k in groups:
 diffs=np.array([flags[f'replay-{s}'][k].astype(float)-flags[f'answers-{s}'][k].astype(float) for s in (7141,7142,7143)]).mean(0)
 rng=np.random.default_rng(2193)
 boots=np.concatenate([diffs[rng.integers(len(diffs),size=(500,len(diffs)))].mean(1) for _ in range(20)])
 effects[k]={'percentage_points':float(100*diffs.mean()),'interval_95':(100*np.quantile(boots,[.025,.975])).tolist()}
result={'counts':counts,'replay_minus_answers':effects}
(root/'summary.json').write_text(json.dumps(result,indent=2))
lines=['# Review examples during tutoring','', 'The same 143 verified corrections from the prior experiment were combined with 143 subjects the starting student answered correctly. Review examples came from the mining pool and were disjoint by subject from the evaluation pools. Both conditions used three epochs and 27 optimizer updates. The mixed condition used batches of up to 16 corrections plus 16 review examples, while the prior answers-only runs used up to 16 corrections per batch. Each correction appeared once per epoch in both conditions. The comparison uses saved results from the previous run, with the same three seeds and exact starting checkpoint.','', '| Model | Reworded / 143 | Taught wording / 143 | Untouched / 1024 | Previously correct / 419 |','|---|---:|---:|---:|---:|']
for n,c in counts.items():lines.append('| '+' | '.join([n]+[str(c[k]) for k in ('reworded','original','untouched','retention')])+' |')
lines+=['','Paired difference in percentage points, replay minus answers-only, averaged over seeds. The interval resamples subjects conditional on these seeds.','','| Outcome | Difference | 95% interval |','|---|---:|---:|']
for k,v in effects.items():lines.append(f"| {k} | {v['percentage_points']:+.2f} | {v['interval_95'][0]:+.2f} to {v['interval_95'][1]:+.2f} |")
lines+=['','Subjects and prompts were already used in the preceding comparison, so this is an exploratory follow-up. First-token exact match and fixed rewording templates limit what can be concluded. The saved PEFT adapters load on the exact offline-tutor/tutored-model checkpoint.','']
(root/'results.md').write_text('\n'.join(lines))
print('\n'.join(lines))

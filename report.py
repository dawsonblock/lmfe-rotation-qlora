import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
read=lambda n:json.loads((P/n).read_text())
info=read('inputs.json');old=read('old-screen.json')
index={r['source_row']:r for r in info['mining']}
rows=[index[i] for i in old['training_source_rows']]
ret={r['source_row']:r for r in info['retention_pool']}
groups={'original':rows,'reworded':rows,'untouched':info['untouched'],'retention':[ret[i] for i in old['retention_source_rows']],'fresh':read('fresh.json')}
pred={'baseline':read('out/baseline.json')}
checks=read('out/reload-check.json')
for seed in (7141,7142,7143):
 configs=[read(f'out/{arm}-{seed}/training.json') for arm in ('answers','rotation','shuffled')]
 assert len({a['initial_adapter_sha256'] for a in configs})==1
 assert all(a['updates']==27 for a in configs)
 assert configs[1]['orthogonality_error']<1e-3 and configs[1]['rotation_delta']>0 and configs[1]['skew_gradient_norm']>0
 assert all(v==24 for v in checks[str(seed)].values())
 for arm in ('answers','rotation','shuffled'):pred[f'{arm}-{seed}']=read(f'out/{arm}-{seed}/evaluation.json')
hits={name:{k:np.array([p==r['target_id'] for p,r in zip(values[k],v,strict=True)]) for k,v in groups.items()} for name,values in pred.items()}
scores={name:{k:int(v.sum()) for k,v in values.items()} for name,values in hits.items()}
diffs={}
for reference in ('answers','shuffled'):
 diffs[reference]={}
 for k in groups:
  d=np.mean([hits[f'rotation-{s}'][k].astype(float)-hits[f'{reference}-{s}'][k].astype(float) for s in (7141,7142,7143)],axis=0)
  rng=np.random.default_rng(18632)
  boot=np.concatenate([d[rng.integers(len(d),size=(500,len(d)))].mean(1) for _ in range(20)])
  diffs[reference][k]={'percentage_points':100*float(d.mean()),'interval95':(100*np.quantile(boot,[.025,.975])).tolist()}
metrics={str(s):read(f'out/rotation-{s}/training.json') for s in (7141,7142,7143)}
summary={'sizes':{k:len(v) for k,v in groups.items()},'scores':scores,'rotation_minus':diffs,'component_metrics':metrics,'reload_check':checks}
(P/'summary.json').write_text(json.dumps(summary,indent=2))
lines=['# Trainable rotation with QLoRA','',
 'A trainable 128-dimensional orthogonal rotation was inserted at block 13 of the 4-bit NF4 Qwen2.5-1.5B student. The rotation acts in the student’s previously fitted principal-component subspace on every token. It starts as identity and uses a Cayley transform of a learned skew-symmetric matrix. The component and rank-8 QLoRA adapters are trained together on the same 143 corrections. The teacher is disconnected throughout training and evaluation.','',
 'The rotation arm optimizes answer cross-entropy plus six times cosine distance between the component output at the subject token and the saved teacher state mapped into the student space. Answers-only omits the component and teacher target. The shuffled arm has the same component and loss but uses a different subject’s target. All arms use the same examples, steps, LoRA initialization and three seeds. The matching map and teacher targets were fitted and captured before this experiment.','',
 '| Model | Taught / 143 | Reworded / 143 | Untouched / 1024 | Previously correct / 419 | Fresh / 955 |','|---|---:|---:|---:|---:|---:|']
for n,v in scores.items():lines.append('| '+' | '.join([n]+[str(v[k]) for k in groups])+' |')
lines+=['','Rotation minus each control in percentage points, averaged across three seeds. The interval resamples subjects, conditional on these seeds.','','| Outcome | vs answers-only | vs shuffled target |','|---|---:|---:|']
for k in groups:
 a=diffs['answers'][k];b=diffs['shuffled'][k]
 lines.append(f"| {k} | {a['percentage_points']:+.2f} [{a['interval95'][0]:+.2f}, {a['interval95'][1]:+.2f}] | {b['percentage_points']:+.2f} [{b['interval95'][0]:+.2f}, {b['interval95'][1]:+.2f}] |")
lines+=['','The rotation remained orthogonal within numerical tolerance and moved away from identity for all seeds. Each saved rotation adapter was reloaded in a fresh model and reproduced 24 predictions per evaluation group. The 955-subject set and the other prompts were examined in earlier experiments, so this is exploratory. Correctness uses first-token exact match. This is a learned transform within the student space inspired by the cross-model map, rather than the Stanford activation-swapping method.','']
(P/'results.md').write_text('\n'.join(lines));print('\n'.join(lines))

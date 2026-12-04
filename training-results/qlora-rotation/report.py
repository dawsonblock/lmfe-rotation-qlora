import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
info=read(P/'inputs.json'); old=read(P/'old-screen.json')
pool={r['source_row']:r for r in info['mining']}
rows=[pool[i] for i in old['training_source_rows']]
ret={r['source_row']:r for r in info['retention_pool']}
groups={'reworded':rows,'original':rows,'untouched':info['untouched'],
        'retention':[ret[i] for i in old['retention_source_rows']], 'fresh':read(P/'fresh.json')}
pred={'baseline':read(P/'out/baseline.json')}
for seed in (7141,7142,7143):
 a=read(P/f'out/answers-{seed}/training.json');b=read(P/f'out/aligned-{seed}/training.json')
 assert a['initial_adapter_sha256']==b['initial_adapter_sha256'] and a['updates']==b['updates']==27
 for arm in ('answers','aligned'):
  pred[f'{arm}-{seed}']=read(P/f'out/{arm}-{seed}/evaluation.json')
hits={name:{k:np.array([p==r['target_id'] for p,r in zip(values[k],v,strict=True)]) for k,v in groups.items()} for name,values in pred.items()}
scores={name:{k:int(v.sum()) for k,v in values.items()} for name,values in hits.items()}
diffs={}
for k,rr in groups.items():
 d=np.mean([hits[f'aligned-{seed}'][k].astype(float)-hits[f'answers-{seed}'][k].astype(float) for seed in (7141,7142,7143)],axis=0)
 rng=np.random.default_rng(4471)
 boots=np.concatenate([d[rng.integers(len(d),size=(500,len(d)))].mean(1) for _ in range(20)])
 diffs[k]=dict(percentage_points=float(100*d.mean()),interval95=(100*np.quantile(boots,[.025,.975])).tolist())
out={'sizes':{k:len(v) for k,v in groups.items()},'scores':scores,'aligned_minus_answers':diffs}
(P/'summary.json').write_text(json.dumps(out,indent=2))
lines=['# Rotation-assisted QLoRA','','The prior tutored Qwen2.5-1.5B student was loaded in double-quantized NF4 with FP16 compute. The frozen Qwen2.5-7B teacher supplied activations for 143 previously verified corrections and was unloaded before training. A rank-128 centered and scaled orthogonal map aligned donor block 13 with freshly collected quantized student block 13 outputs using 1,426 subject-disjoint anchor facts. The aligned arm used cross-entropy plus six times cosine distance to the rotated teacher state. The control used cross-entropy alone. Both arms used the same corrections, order, initial LoRA adapter, 27 updates, three seeds and batch size 16.','', '| Model | Reworded / 143 | Original / 143 | Untouched / 1024 | Previous correct / 419 | Fresh / 955 |','|---|---:|---:|---:|---:|---:|']
for n,v in scores.items():lines.append('| '+' | '.join([n]+[str(v[k]) for k in groups])+' |')
lines+=['','Differences in percentage points are aligned minus answers only, averaged across seeds. The interval resamples subjects conditional on those seeds.','','| Outcome | Difference | 95% interval |','|---|---:|---:|']
for k,v in diffs.items():lines.append(f"| {k} | {v['percentage_points']:+.2f} | {v['interval95'][0]:+.2f} to {v['interval95'][1]:+.2f} |")
lines+=['','These examples were selected and evaluated in prior experiments. The 955 subject set remains held out from training, though its earlier reported results make this an exploratory repeat. Correctness uses the first generated token and fixed rewording templates. The prior review-trained FP16 model is a different training and precision condition.','']
(P/'results.md').write_text('\n'.join(lines))
print('\n'.join(lines))

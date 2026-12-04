import json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
rows=json.loads((p/'inputs.json').read_text())
pred=json.loads((p/'predictions.json').read_text())
assert len(rows)==955 and all(len(v)==len(rows) for v in pred.values())
hits={k:np.array([a==r['target_id'] for a,r in zip(v,rows,strict=True)]) for k,v in pred.items()}
base=hits['starting']
metrics={}
for name,h in hits.items():
 metrics[name]={'correct':int(h.sum()),'baseline_correct_retained':int(h[base].sum()),'baseline_wrong_fixed':int(h[~base].sum())}
diff=np.array([hits[f'replay-{s}'].astype(float)-hits[f'answers-{s}'].astype(float) for s in (7141,7142,7143)]).mean(0)
rng=np.random.default_rng(8833)
interval=100*np.quantile(np.concatenate([diff[rng.integers(len(diff),size=(500,len(diff)))].mean(1) for _ in range(20)]),[.025,.975])
s={'n':len(rows),'baseline_correct':int(base.sum()),'metrics':metrics,'replay_minus_answers_percentage_points':100*float(diff.mean()),'paired_subject_bootstrap_95_percentage_points':interval.tolist()}
(p/'summary.json').write_text(json.dumps(s,indent=2))
lines=['# Fresh-subject evaluation of review tutoring','','955 subjects were excluded from all earlier archived input lists and all subjects in the paired tutoring inputs. Both trained conditions were already fixed before these data were evaluated. The baseline and all six adapters use the exact previously tutored checkpoint. Each score requires the reference answer as the first greedy token. This is a same-dataset factual completion test, and model pretraining exposure is unknown.','','| Model | Correct / 955 | Retained starting-correct / '+str(int(base.sum()))+' | Fixed starting-wrong / '+str(int((~base).sum()))+' |','|---|---:|---:|---:|']
for n,m in metrics.items():lines.append(f"| {n} | {m['correct']} | {m['baseline_correct_retained']} | {m['baseline_wrong_fixed']} |")
lines+=['',f"Replay minus answers-only averaged across three matched seeds was {100*diff.mean():+.2f} percentage points, with a paired subject bootstrap 95% interval from {interval[0]:+.2f} to {interval[1]:+.2f}. This interval conditions on these three seeds.",'', 'The review condition used twice as many examples per batch at the same update count. This comparison combines the effects of review data and batch composition. Predictions and source-row IDs are included for inspection.','']
(p/'results.md').write_text('\n'.join(lines));print('\n'.join(lines))

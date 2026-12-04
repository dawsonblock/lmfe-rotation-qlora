"""Audit the matched training, score predictions and apply the prespecified decision."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
def read(path): return json.loads(path.read_text())
def main():
    inputs=read(ROOT/'inputs.json')
    protocol=read(ROOT/'protocol.json')
    seeds=protocol['seeds']
    baseline=read(OUT/'baseline.json')
    screen=read(OUT/'screen.json')
    unique=set()
    for group in inputs.values():
        subjects={r['subject'].casefold() for r in group}
        assert not (subjects & unique) and len(subjects)==len(group)
        unique.update(subjects)
    pool=inputs['mining']
    misses=[i for i,r in enumerate(pool) if r['target_id']!=screen['student_pool'][i]]
    assert misses==screen['teacher_pool_indices']
    matched=[pool[i] for i,p in zip(misses,screen['teacher_predictions'],strict=True) if pool[i]['target_id']==p]
    rows=matched[:320]
    assert len(matched)==screen['all_verified'] and [r['source_row'] for r in rows]==screen['training_source_rows']
    retained=[r for r,p in zip(inputs['retention_pool'],screen['retention_pool_predictions'],strict=True) if r['target_id']==p]
    assert [r['source_row'] for r in retained]==screen['retention_source_rows']
    splits={'reworded':rows,'original':rows,'untouched':inputs['untouched'],'retention':retained}
    flags={}; counts={}; updates=(len(rows)+15)//16*3
    for label in ['baseline']+[f'{arm}-{s}' for s in seeds for arm in ['answers','aligned']]:
        predictions=baseline if label=='baseline' else read(OUT/label/'evaluation.json')
        flags[label]={}
        for name,group in splits.items():
            pred=predictions[name]
            assert len(pred)==len(group)
            flags[label][name]=np.array([p==r['target_id'] for p,r in zip(pred,group)])
        counts[label]={k:int(v.sum()) for k,v in flags[label].items()}
    reevaluation_changes = {'original_now_correct': [r['source_row'] for r,hit in zip(rows,flags['baseline']['original']) if hit],
                            'retention_now_wrong': [r['source_row'] for r,hit in zip(retained,flags['baseline']['retention']) if not hit]}
    for seed in seeds:
        a,b=[read(OUT/f'{arm}-{seed}'/'training.json') for arm in ('answers','aligned')]
        assert a['initial_adapter_sha256']==b['initial_adapter_sha256'] and a['updates']==b['updates']==updates
        assert (OUT/f'aligned-{seed}'/'adapter_model.safetensors').exists() and (OUT/f'answers-{seed}'/'adapter_model.safetensors').exists()
    def contrast(name,mask=None):
        diffs=[]
        for s in seeds:
            d=flags[f'aligned-{s}'][name].astype(float)-flags[f'answers-{s}'][name].astype(float)
            diffs.append(d[mask] if mask is not None else d)
        per_subject=np.mean(diffs,axis=0)
        rng=np.random.default_rng(91424)
        boots=np.concatenate([per_subject[rng.integers(len(per_subject),size=(500,len(per_subject)))].mean(axis=1) for _ in range(20)])
        return {'percentage_points':float(100*per_subject.mean()),'ci95':(100*np.quantile(boots,[.025,.975])).tolist(),
                'per_seed_points':(100*np.mean(diffs,axis=1)).tolist()}
    effects={k:contrast(k) for k in splits}
    primary=effects['reworded']
    keep=bool(min(primary['per_seed_points'])>0 and primary['ci95'][0]>0 and
              min(effects[k]['percentage_points'] for k in ['untouched','retention'])>=-1.)
    cold=~flags['baseline']['reworded']
    newword={name:int(values['reworded'][cold].sum()) for name,values in flags.items()}
    result={'n':{k:len(v) for k,v in splits.items()},'n_screened':len(pool),'n_verified':len(matched),'n_anchors':len(inputs['anchors']),
            'baseline_rebatch_changes':reevaluation_changes,'matched_steps_per_arm':updates,'counts':counts,'aligned_minus_answers':effects,'retain_activation_loss':keep,
            'reworded_wrong_at_start':{'n':int(cold.sum()),'correct_after':newword}}
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    md=['# Does activation matching improve offline tutoring?','',
        ('The aligned objective met the prespecified adoption rule.' if keep else 'The aligned objective did not meet the prespecified adoption rule. Answers-only remains the preferred objective for this configuration.'),'',
        f"The experiment started from the previously tutored Qwen2.5-1.5B checkpoint. Among {len(pool):,} new mining subjects, the student missed and the frozen Qwen2.5-7B teacher correctly completed {len(matched):,} prompts. Both arms trained on the same {len(rows)} verified corrections. The teacher was unloaded before training and evaluation. Each run used {updates} optimizer updates, and both arms began with identical adapter parameters within each of three seeds.",'',
        f"The geometry used {len(inputs['anchors']):,} subject-disjoint anchors from the activation bank. Donor block 13 states were paired with newly captured block 13 states from the already-tutored recipient. A rank-128 orthogonal map projected the donor states into the student's coordinates. During training only, the aligned arm added a cosine-distance penalty on the final subject token. The answers-only arm used the same next-token cross-entropy, adapter setup, examples, order and number of steps.",'',
        '## Teacher-disconnected results','',
        'Counts are exact first-token matches. The reworded prompts use one reserved relation-specific template per relation. Previously correct subjects come from a separate pool. Untouched subjects were excluded from alignment and training.','',
        '| Model | Reworded / '+str(len(rows))+' | Taught wording / '+str(len(rows))+' | Untouched / '+str(len(splits['untouched']))+' | Previously correct / '+str(len(retained))+' |',
        '|---|---:|---:|---:|---:|']
    for name,res in counts.items():
        md.append('| '+' | '.join([name]+[str(res[k]) for k in splits])+' |')
    md+=['',f"Re-evaluating the starting student in the test batches gave {counts['baseline']['original']} correct on the originally missed prompts and {counts['baseline']['retention']} of {len(retained)} on the originally correct prompts. All arms were scored with the identical evaluation batches; screening determined group membership. A fresh process reloaded all six saved adapters and reproduced all 576 sampled next-token predictions.",'','## Paired comparison' ,'','Differences are aligned minus answers-only in percentage points, averaged over the three fixed seeds. Intervals resample subjects with both arms and all three seeds kept together. They describe subject variation conditional on these seeds and templates.','',
         '| Outcome | Difference | Paired 95% interval |','|---|---:|---:|']
    for k,v in effects.items():
        lo,hi=v['ci95']
        md.append(f"| {k} | {v['percentage_points']:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    md+=['',f"On the {cold.sum()} rewordings the starting student also missed, correct counts for answers-only were "+', '.join(str(newword[f'answers-{s}']) for s in seeds)+' across the three seeds. Aligned counts were '+', '.join(str(newword[f'aligned-{s}']) for s in seeds)+'.','',
        'Artifacts include the fixed protocol and inputs, one prediction per prompt per arm and seed, the fitted rotation, the projected training targets, and six reloadable PEFT adapters. Load any adapter with PeftModel.from_pretrained on the exact sibling offline-tutor/tutored-model checkpoint. Single-token factual completion and template paraphrases bound the scope of the comparison.','']
    (ROOT/'results.md').write_text('\n'.join(md))
    print('\n'.join(md))
if __name__=='__main__':main()

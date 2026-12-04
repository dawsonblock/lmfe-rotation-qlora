"""Create the validation heatmap and the held-out comparison."""
from pathlib import Path
import json,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_text())
def main():
    s=read('summary.json');p=read('block-probes.json');roles=s['selection']
    scr=read('out/fresh-screening.json')
    targets=[scr['targets'][a] for a,b in scr['pairs']]
    assert targets==p['targets']
    assert set(p['indices'])=={i for pair in scr['pairs'] for i in pair}
    assert all(len(p[k])==len(p['indices']) for k in ['recipient_predictions','donor_predictions'])
    test=read('out/test.json')
    probe_counts={};agreements={}
    fixed={f'd{d}-r{r}' for d,r in p['fixed_probes']}
    assert set(p['test'])==fixed.union(test)
    for name,modes in p['test'].items():
        probe_counts[name]={}
        if name in test:agreements[name]={}
        for mode,v in modes.items():
            pred=v['predictions']
            assert len(pred)==v['n']==len(targets) and sum(i==j for i,j in zip(pred,targets))==v['correct']
            probe_counts[name][mode]=v['correct']
            if name in test:
                agreements[name][mode]=sum(i==j for i,j in zip(pred,test[name][mode]['predictions']))
    s['fixed_probes']={k:probe_counts[k] for k in probe_counts if k in fixed}
    s['replay_argmax_agreement']=agreements
    s['replay_scores']={k:probe_counts[k] for k in test}
    s['replay_unswapped_recall']={k:sum(a==scr['targets'][i] for a,i in zip(p[k+'_predictions'],p['indices'])) for k in ['donor','recipient']}
    s['replay_subjects']=len(p['indices'])
    (root/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
    dat=np.zeros((28,28))
    for d in range(28):
        for g in read(f'out/validation-d{d:02d}.json'):dat[d,g['recipient']]=g['correct']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7.4,6),layout='constrained')
    im=ax.imshow(dat,aspect='equal',origin='lower',interpolation='nearest',cmap='viridis',vmin=0)
    ax.set(xlabel='Recipient block · Qwen2.5-1.5B',ylabel='Donor block · Qwen2.5-7B',xticks=[0,3,6,9,12,15,18,21,24,27],yticks=[0,3,6,9,12,15,18,21,24,27])
    ax.set_title('Frozen activation transfer by block',loc='left',fontweight='bold',pad=35,fontsize=15)
    marks=[('previous','s','white','Previous 9 → 5'),('selected','*','#fa785c','Validation winner')]
    for k,marker,c,label in marks:
        d,r=roles[k]
        ax.scatter([r],[d],s=145 if marker=='*' else 100,marker=marker,facecolors='none' if marker=='s' else c,edgecolors=c if marker=='s' else 'black',linewidth=1.2)
    handles=[Line2D([],[],marker='s',color='gray',linestyle='None',markerfacecolor='none',label='Previous 9 → 5'),Line2D([],[],marker='*',color='#fa785c',markeredgecolor='black',linestyle='None',markersize=12,label='Validation winner')]
    ax.legend(handles=handles,loc='lower left',bbox_to_anchor=(-.03,1.0),ncol=2,frameon=False,borderpad=0)
    fig.colorbar(im,ax=ax,shrink=.82,label=f"Donor answers transferred out of {s['validation']} validation swaps")
    fig.savefig(root/'validation-heatmap.png',dpi=165);plt.close(fig)
    ref=f"d{roles['selected'][0]}-r{roles['selected'][1]}"
    report=f"""# Frozen activation swaps across decoder blocks

All 784 donor–recipient block combinations were evaluated on the same {s['validation']} validation swaps. Each centered, scaled orthogonal map was fitted to {s['fit']} jointly recalled facts with {s['rank']} principal components. Both base models stayed frozen in NF4. A forward hook replaced the recipient's hidden state at the final subject token, and success required the single greedy next token to equal the donor's answer. Block indices start at zero.

## Held-out transfer

The validation winner was **{ref}**. The held-out pool contained {s['test_screened']} previously unused subjects. Both models independently recalled {s['test_jointly_recalled']}. Same-relation pairing with different subjects and different answers yielded {s['test_pairs']} swaps. A donor is used at most once, while some recipient prompts can be reused. The ratios below describe this set of swaps.

| Pair | Validation hits | Aligned | Shuffled | Random rotation | Self-swap | No swap |
|---|---:|---:|---:|---:|---:|---:|
"""
    for k,v in s['test'].items():
        report+=f"| {k} | {s['validation_scores'][k]} | {v['aligned']} | {v['shuffled']} | {v['random']} | {v['self']} | {v['no_swap']} |\n"
    report+="""
## Fixed early, middle and late block probes

These block pairs were fixed before validation scores were observed. A separate model load recaptured donor and recipient states on the held-out paired subjects. All counts below use the same held-out pairs. The recipient's own state for the donor subject supplies the self-swap reference.

| Donor → recipient | Aligned | Shuffled | Self-swap | No swap |
|---|---:|---:|---:|---:|
"""
    for d,r in p['fixed_probes']:
        v=probe_counts[f'd{d}-r{r}']
        report+=f"| {d} → {r} | {v['aligned']} | {v['shuffled']} | {v['self']} | {v['no_swap']} |\n"
    report+="""
## Reproduction

The evidence archive contains the pinned model revisions, frozen split files, validation predictions for every block pair, eligibility records, selected maps, raw test predictions and verification code. To rerun on a CUDA GPU, stage the pinned Qwen2.5-7B and Qwen2.5-1.5B checkpoints in the working directory as `teacher` and `base` and create `teacher.ready` and `base.ready` when those downloads finish. Run `sweep.py` with the package versions recorded in `out/environment.json`. To run the supplementary replay, run `block_probes.py` once the main experiment has finished and the packaging process has created `manifest.json`, or create that marker after standalone execution. The experiment uses one model pair and single-token factual completions.
"""
    valmax=int(dat.max())
    tied=np.argwhere(dat==valmax)
    tied_text=', '.join(f'{d} → {r}' for d,r in tied)
    zero=np.flatnonzero(dat.max(0)==0).tolist()
    report+=f"\n## Validation and replay details\n\nThe {len(tied)} pairs tied for the highest validation count ({valmax}/{s['validation']}) were {tied_text}. The preset tie-break favored the lower donor index, then the lower recipient index. Recipient blocks {zero} had zero transfers across every donor in validation.\n"
    report+=f"\nThe fitting pool had 229 historical candidates. Under the fresh frozen-model recheck, {s['fit']} qualified. The refitted reference therefore uses a slightly different sample and numerical fit from the earlier 9 → 5 map. In the test batching, the unchanged model gave its own expected answer on {s['checks'][ref]['unchanged_recipient_answer']} of {s['test_pairs']} prompts. Replacing its subject state with its own cached state retained the unchanged argmax on {s['checks'][ref]['identity_same_argmax']} of those prompts. Neither control transferred a donor answer.\n"
    for name in test:
        ag=s['replay_argmax_agreement'][name]['aligned'];hits=s['replay_scores'][name]['aligned']
        report+=f"\nFresh-state replay at {name} matched {ag}/{s['test_pairs']} original aligned next-token predictions and scored {hits}/{s['test_pairs']} donor-answer hits.\n"
    (root/'results.md').write_text(report)
    files=[*root.glob('*.py'),*root.glob('*.json'),root/'results.md',root/'validation-heatmap.png',root/'gpu.log',*sorted((root/'out').glob('*'))]
    with zipfile.ZipFile(root/'frozen-block-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.is_file():z.write(f,f.relative_to(root))
    with zipfile.ZipFile(root/'frozen-block-evidence.zip') as z:
        assert z.testzip() is None and len([n for n in z.namelist() if n.startswith('out/validation-d')])==28
        print('Verified evidence',len(z.namelist()),'files')
if __name__=='__main__':main()

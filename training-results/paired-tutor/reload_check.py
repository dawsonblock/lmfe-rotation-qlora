"""Check saved adapters in a new process against the first batch of each evaluation."""
import json
from pathlib import Path
from peft import PeftModel
from transformers import AutoTokenizer
from experiment import SEEDS, OUT, collect, load, wait, write

def main():
    wait('out/environment.json')
    inputs=json.loads(Path('inputs.json').read_text())
    screen=json.loads((OUT/'screen.json').read_text())
    by_id={r['source_row']:r for k in ('mining','retention_pool') for r in inputs[k]}
    trained=[by_id[i] for i in screen['training_source_rows'][:24]]
    held=[by_id[i] for i in screen['retention_source_rows'][:24]]
    groups={'original':trained,'reworded':trained,'untouched':inputs['untouched'][:24],'retention':held}
    pad=AutoTokenizer.from_pretrained('student',local_files_only=True).eos_token_id
    base=load('student')
    model=None
    checks={}
    for seed in SEEDS:
        for arm in ('answers','aligned'):
            name=f'{arm}-{seed}'
            if model is None:model=PeftModel.from_pretrained(base,str(OUT/name),adapter_name=name)
            else:model.load_adapter(str(OUT/name),adapter_name=name)
            model.set_adapter(name)
            model.eval()
            expected=json.loads((OUT/name/'evaluation.json').read_text())
            checks[name]={}
            for k,group in groups.items():
                pred,_=collect(model,group,pad,para=k=='reworded')
                assert pred==expected[k][:len(group)],(name,k)
                checks[name][k]=len(pred)
    write('reload-check.json',checks)
    print('Reloaded successfully',flush=True)
if __name__=='__main__':main()

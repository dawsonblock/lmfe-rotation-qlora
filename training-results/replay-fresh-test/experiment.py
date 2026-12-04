import json
from pathlib import Path
from peft import PeftModel
from transformers import AutoTokenizer
from base_experiment import load,collect,wait,write,SEEDS,OUT

wait('student.ready')
rows=json.loads(Path('inputs.json').read_text())
pad=AutoTokenizer.from_pretrained('student',local_files_only=True).eos_token_id
base=load('student')
predictions={'starting':collect(base,rows,pad)[0]}
model=None
for seed in SEEDS:
 for arm in ('answers','replay'):
  name=f'{arm}-{seed}'
  if model is None:model=PeftModel.from_pretrained(base,'adapters/'+name,adapter_name=name)
  else:model.load_adapter('adapters/'+name,adapter_name=name)
  model.set_adapter(name);model.eval()
  predictions[name]=collect(model,rows,pad)[0]
  print(name,'complete',flush=True)
write(OUT/'predictions.json',predictions)
print('COMPLETE',flush=True)

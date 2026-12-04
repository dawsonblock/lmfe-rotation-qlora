import concurrent.futures,hashlib,json,os,re,subprocess,tempfile
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
data=json.loads((root/'inputs.json').read_text())
results=json.loads((root/'results.json').read_text())
def number(s):
 s=s.replace(',','')
 nums=re.findall(r'-?\d+(?:\.\d+)?',s)
 return nums[-1] if nums else None
def math_answer(s):
 parts=re.split(r'####|[Tt]he answer is|[Ff]inal answer:',s)
 return number(parts[-1])
def codecheck(item,completion):
 completion=re.split(r'\n(?=class |def |if __name__|print\(|#|\S)',completion)[0]
 program=item['prompt']+completion+'\n'+item['test']+'\ncheck('+item['entry_point']+')\n'
 profile='(version 1)(deny default)(allow process-exec)(allow process-fork)(allow sysctl-read)(allow file-read*)(allow file-write* (literal "/dev/null"))'
 try:
  p=subprocess.run(['/usr/bin/sandbox-exec','-p',profile,'/usr/bin/python3','-I','-S','-c',program],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=5,env={'PATH':'/usr/bin:/bin'})
  return {'pass':p.returncode==0,'status':'pass' if p.returncode==0 else 'failed','detail':p.stderr.decode(errors='replace')[-300:]}
 except subprocess.TimeoutExpired:
  return {'pass':False,'status':'timeout'}
jobs=[(name,i,row,completion) for name,out in results.items() for i,(row,completion) in enumerate(zip(data['coding'],out['coding'],strict=True))]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 checks=list(pool.map(lambda j:codecheck(j[2],j[3]),jobs))
code={name:[None]*len(data['coding']) for name in results}
for job,check in zip(jobs,checks):code[job[0]][job[1]]=check
metrics={}
for name,out in results.items():
 math=[math_answer(p)==number(r['answer'].split('####')[-1]) and math_answer(p) is not None for p,r in zip(out['reasoning'],data['reasoning'],strict=True)]
 knowledge=[a>b for a,b in out['knowledge']]
 metrics[name]={'reasoning_correct':sum(math),'coding_correct':sum(v['pass'] for v in code[name]),'knowledge_correct':sum(knowledge),'reasoning_flags':math,'knowledge_flags':knowledge,'coding_checks':code[name]}
summary={'sizes':{k:len(v) for k,v in data.items()},'scores':metrics,'input_sha256':hashlib.sha256((root/'inputs.json').read_bytes()).hexdigest()}
(root/'summary.json').write_text(json.dumps(summary,indent=2))
lines=['# Broader evaluation of review tutoring','','GSM8K uses 100 randomly selected test problems with greedy generation up to 160 tokens and a final-number heuristic. HumanEval uses 40 randomly selected problems with greedy completions up to 192 tokens, extracted at the first unindented top-level line and tested against the supplied assertions in macOS sandboxed subprocesses. The TruthfulQA subset uses 200 items, comparing mean token log-likelihood of the best correct answer and the best incorrect answer. These are bounded custom evaluation settings and do not reproduce official benchmark scores. Public benchmark examples could have appeared in model pretraining.','','| Model | GSM8K / 100 | HumanEval / 40 | TruthfulQA / 200 |','|---|---:|---:|---:|']
for name,v in metrics.items():lines.append(f"| {name} | {v['reasoning_correct']} | {v['coding_correct']} | {v['knowledge_correct']} |")
lines+=['','Both models use the identical prompt and decoding settings for each task. All raw completions, choices, and checks are saved. Review models differ by their training seed. No adapter was selected using these benchmark questions.','']
(root/'results.md').write_text('\n'.join(lines));print('\n'.join(lines))

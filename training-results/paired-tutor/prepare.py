"""Freeze one factual row per subject and construct a rewording without looking at predictions."""
import json
import random
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parent
BANK=ROOT.parent/'activation-bank'
TEMPLATES={
    'P101':"The field in which {} specializes is",
    'P108':"The employer that {} works for is",
    'P127':"The owner of {} is",
    'P1303':"The musical instrument played by {} is the",
    'P131':"The area where {} is located is",
    'P138':"The namesake of {} is",
    'P140':"The religion associated with {} is",
    'P159':"The place where {} has its headquarters is",
    'P178':"The developer responsible for {} was",
    'P190':"A city twinned with {} is",
    'P264':"The recording label associated with {} is",
    'P276':"The place where one can find {} is",
    'P36':"The city serving as the capital of {} is",
    'P364':"The language originally used in {} was",
    'P39':"The office or position held by {} was",
    'P407':"The language used in {} is",
    'P463':"An organization to which {} belongs is",
    'P641':"The sport in which {} competes is",
}
read=lambda p:[json.loads(s) for s in p.read_text().splitlines()]
def main():
    tok=Tokenizer.from_file(str(ROOT.parent/'offline-tutor/tutored-model/tokenizer.json'))
    eligible=read(BANK/'eligible.jsonl')
    rng=random.Random(129745)
    rng.shuffle(eligible)
    usable=[]
    seen=set()
    for r in eligible:
        sub=r['subject'].casefold()
        if r['prior_subject_sources'] or sub in seen or r['relation'] not in TEMPLATES:
            continue
        para=TEMPLATES[r['relation']].format(r['subject'])
        if re.search(r'(?<!\w)'+re.escape(r['answer'].strip())+r'(?!\w)',r['prompt']+' '+para,re.I):
            continue
        ids=tok.encode(para,add_special_tokens=False).ids
        if para==r['prompt'] or tok.encode(para+r['answer'],add_special_tokens=False).ids!=ids+[r['target_id']]:
            continue
        seen.add(sub)
        usable.append({k:r[k] for k in ['source_row','subject','prompt','relation','answer','input_ids','subject_pos','target_id']} |
                      dict(paraphrase=para,paraphrase_ids=ids))
    print("Eligible fresh distinct subjects",len(usable)); assert len(usable)>=4500
    sets={'untouched':usable[:1024], 'retention_pool':usable[1024:2048], 'mining':usable[2048:6200]}
    anchors=read(BANK/'facts.jsonl')
    rng.shuffle(anchors)
    fit=[]
    for r in anchors:
        key=r['subject'].casefold()
        if not r['prior_subject_sources'] or key in seen:
            continue
        fit.append({k:r[k] for k in ['source_row','bank_row','subject','input_ids','subject_pos','target_id']})
        seen.add(key)
    sets['anchors']=fit
    donor=np.load(BANK/'donor.npy',mmap_mode='r',allow_pickle=False)
    np.savez_compressed(ROOT/'anchor-donor.npz',states=donor[[r['bank_row'] for r in fit],13,:])
    (ROOT/'inputs.json').write_text(json.dumps(sets,ensure_ascii=False))
    print({k:len(v) for k,v in sets.items()})
if __name__=='__main__':main()

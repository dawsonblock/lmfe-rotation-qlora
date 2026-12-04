"""Reconstruct the exact previous merged student and check both weight hashes."""
import gc
import hashlib
import os
from pathlib import Path
import shutil
import time

from peft import PeftModel
from transformers import AutoModelForCausalLM
import torch

def wait(path):
    for _ in range(450):
        if Path(path).exists():
            return
        time.sleep(2)
    raise TimeoutError(path)

def build():
    wait('base.ready')
    stages = [('base','initial-adapter','prior','79641811740d706d674bd259b31fe88293026f9090cefccca9831a1f25c4e533'),
              ('prior','tutor-adapter','student','646581dbd4bda63cb4f089a1eb47ac1278ed19305d51fe8ac2003596523b0d0e')]
    for src, adapter, dest, checksum in stages:
        model=AutoModelForCausalLM.from_pretrained(src,local_files_only=True,torch_dtype=torch.float32)
        model=PeftModel.from_pretrained(model,adapter).merge_and_unload(safe_merge=True)
        model.half().save_pretrained(dest,safe_serialization=True)
        del model
        gc.collect()
        with open(Path(dest)/'model.safetensors','rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        print(dest,actual,flush=True)
        assert actual==checksum
        for p in Path('base').iterdir():
            if p.is_file() and p.suffix in ('.json','.txt','.jinja','.model') and p.name not in ('config.json','generation_config.json'):
                shutil.copy(p,Path(dest)/p.name)
    Path('student.ready').touch()

if __name__=='__main__':
    build()

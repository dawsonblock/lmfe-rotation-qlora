"""Download the pinned base and reconstruct the exact starting student."""
import gc
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM
import torch

BASE_REVISION = '8faed761d45a263340a0528343f099c05c9a4323'
STAGES = [
    ('base', 'starting-adapters/initial-adapter', 'prior',
     '79641811740d706d674bd259b31fe88293026f9090cefccca9831a1f25c4e533'),
    ('prior', 'starting-adapters/tutor-adapter', 'student',
     '646581dbd4bda63cb4f089a1eb47ac1278ed19305d51fe8ac2003596523b0d0e'),
]

def main():
    snapshot_download('Qwen/Qwen2.5-1.5B', revision=BASE_REVISION, local_dir='base',
                      allow_patterns=['*.json', '*.txt', '*.model', '*.safetensors', '*.jinja', 'LICENSE*'])
    for source, adapter, destination, expected in STAGES:
        model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, torch_dtype=torch.float32)
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
        model.half().save_pretrained(destination, safe_serialization=True)
        del model
        gc.collect()
        with (Path(destination) / 'model.safetensors').open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'{destination} checksum mismatch: {actual}')
        for path in Path('base').iterdir():
            if path.is_file() and path.suffix in ('.json', '.txt', '.jinja', '.model') and path.name not in ('config.json', 'generation_config.json'):
                shutil.copy(path, Path(destination) / path.name)
        print(f'{destination} verified: {actual}', flush=True)
    Path('student.ready').touch()

if __name__ == '__main__':
    main()

"""Generate with one saved QLoRA adapter and its teacher-free rotation."""
import argparse
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoTokenizer
from base_experiment import load
from rotator import from_map

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('prompt', help='A factual completion prompt')
    parser.add_argument('--seed', choices=['7141', '7142', '7143'], default='7141')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    args = parser.parse_args()
    folder = Path('out') / ('rotation-' + args.seed)
    tokenizer = AutoTokenizer.from_pretrained('student', local_files_only=True)
    model = PeftModel.from_pretrained(load('student'), str(folder)).eval()
    component = from_map('rotation.npz').to('cuda')
    component.load_state_dict(torch.load(folder / 'rotator.pt', map_location='cuda', weights_only=True))
    component.eval()
    handle = component.install(model)
    try:
        inputs = tokenizer(args.prompt, return_tensors='pt', add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        continuation = result[0, inputs['input_ids'].shape[1]:]
        print(tokenizer.decode(continuation, skip_special_tokens=True))
    finally:
        handle.remove()

if __name__ == '__main__':
    main()

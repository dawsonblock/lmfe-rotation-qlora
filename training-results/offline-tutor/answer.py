"""Answer with the standalone student and optionally consult the teacher."""
import argparse
from pathlib import Path
from inference import generate,load,read,release,teacher_prompt

def answer(prompt,student_path,teacher_path,policy):
    model,tok=load(student_path)
    first=generate(model,tok,[prompt])[0]
    del model,tok
    release()
    use=teacher_path is not None and first['confidence']<policy['threshold']
    if use:
        model,tok=load(teacher_path,quantized=True)
        final=generate(model,tok,[teacher_prompt(prompt,policy['demonstrations'])])[0]
    else:final=first
    return dict(answer=final['completion'],student_answer=first['completion'],confidence=first['confidence'],used_teacher=use)

if __name__=='__main__':
    import json
    ap=argparse.ArgumentParser()
    ap.add_argument('prompt')
    ap.add_argument('--student',type=Path,required=True)
    ap.add_argument('--teacher',type=Path,help='Optional local pinned 7B checkpoint for the CUDA/NF4 fallback')
    ap.add_argument('--policy',type=Path,default=Path(__file__).resolve().parent/'policy.json')
    args=ap.parse_args()
    print(json.dumps(answer(args.prompt,args.student,args.teacher,read(args.policy)),ensure_ascii=False,indent=2))

# Teacher-free layer selection

All nine candidates received the same 339 verified teacher answers, training order, adapter configuration and 172 optimizer updates. Each candidate also matched the final subject-token state at one student block to the projected teacher state at one donor block. Maps used 229 jointly recalled training facts. The answers-only control used the same settings and omitted the state-matching loss. Training used one seed.

Validation and test each used unseen subjects drawn from the same 16 CounterFact relations. All 1,536 subjects were distinct and also excluded from the prior 4,000-prompt experiment and its subsequent 1,024-question evaluation. No exclusion from the original models' pretraining corpora can be established.

## Validation

Each cell is the number of reference answers found in eight generated tokens, out of 512. Ties use immediate exact-answer hits on single-token references. The original student scored 114 and the answers-only control scored 181.

| Teacher block / student block | 5 | 9 | 13 |
|---|---:|---:|---:|
| 5 | 183 | 184 | 188 |
| 9 | 185 | 180 | 188 |
| 13 | 184 | 180 | 189 |

## Held-out results

The validation-selected layer pair was `d13-r13`. The configuration selected across all models was `d13-r13`. The test included 64 prompts per relation. The 32-token sensitivity check used a fixed subset of 16 prompts per relation. All candidates received the same prompts with greedy decoding. Run `report.py` to recompute comparisons from individual predictions.

| Configuration | Reference within eight tokens / 1,024 |
|---|---:|
| baseline | 252 |
| output | 403 |
| d9-r5 | 398 |
| d13-r13 | 402 |
| standalone | 405 |

## Reproduce the experiment

The evidence archive contains the frozen inputs, code, trained adapters, protocol and prediction records. To repeat training, extract the archive to an empty directory, place a local copy of the pinned Qwen2.5-1.5B base checkpoint in `base`, and use a fresh results directory. Install compatible versions of Python, PyTorch, Transformers, PEFT, NumPy and SciPy. Training library versions are recorded in `out/environment.json`. The evaluation needs no donor model or network connection once the base checkpoint is available.

```bash
HF_HUB_OFFLINE=1 python sweep.py --inputs inputs --base base --out repeated-results
```

The packaged `prepare.py` documents how the inputs were derived from the prior state-swap evidence and donor predictions. The frozen inputs suffice for retraining. The full merged weights are distributed separately in the sibling `standalone-model` directory.

## Generation length on the same 256 subjects

| Model | 1 token | 8 tokens | 32 tokens |
|---|---:|---:|---:|
| baseline | 31 | 59 | 75 |
| output | 79 | 102 | 115 |
| standalone | 80 | 103 | 113 |

This counts the reference appearing in the generated text. Longer answers can mention it after an incorrect or unrelated opening. The eight-token comparison on the full fresh test was the primary outcome.

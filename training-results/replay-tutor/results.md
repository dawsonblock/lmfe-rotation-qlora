# Review examples during tutoring

The same 143 verified corrections from the prior experiment were combined with 143 subjects the starting student answered correctly. Review examples came from the mining pool and were disjoint by subject from the evaluation pools. Both conditions used three epochs and 27 optimizer updates. The mixed condition used batches of up to 16 corrections plus 16 review examples, while the prior answers-only runs used up to 16 corrections per batch. Each correction appeared once per epoch in both conditions. The comparison uses saved results from the previous run, with the same three seeds and exact starting checkpoint.

| Model | Reworded / 143 | Taught wording / 143 | Untouched / 1024 | Previously correct / 419 |
|---|---:|---:|---:|---:|
| baseline | 35 | 0 | 378 | 418 |
| answers-7141 | 47 | 35 | 387 | 405 |
| replay-7141 | 47 | 36 | 393 | 407 |
| answers-7142 | 45 | 33 | 389 | 405 |
| replay-7142 | 45 | 35 | 395 | 407 |
| answers-7143 | 46 | 35 | 388 | 407 |
| replay-7143 | 47 | 34 | 396 | 408 |

Paired difference in percentage points, replay minus answers-only, averaged over seeds. The interval resamples subjects conditional on these seeds.

| Outcome | Difference | 95% interval |
|---|---:|---:|
| original | +0.47 | -0.93 to +2.10 |
| reworded | +0.23 | -2.10 to +2.80 |
| untouched | +0.65 | +0.10 to +1.27 |
| retention | +0.40 | -0.32 to +1.19 |

Subjects and prompts were already used in the preceding comparison, so this is an exploratory follow-up. First-token exact match and fixed rewording templates limit what can be concluded. The saved PEFT adapters load on the exact offline-tutor/tutored-model checkpoint.

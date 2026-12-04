# Does activation matching improve offline tutoring?

The aligned objective did not meet the prespecified adoption rule. Answers-only remains the preferred objective for this configuration.

The experiment started from the previously tutored Qwen2.5-1.5B checkpoint. Among 3,934 new mining subjects, the student missed and the frozen Qwen2.5-7B teacher correctly completed 143 prompts. Both arms trained on the same 143 verified corrections. The teacher was unloaded before training and evaluation. Each run used 27 optimizer updates, and both arms began with identical adapter parameters within each of three seeds.

The geometry used 1,426 subject-disjoint anchors from the activation bank. Donor block 13 states were paired with newly captured block 13 states from the already-tutored recipient. A rank-128 orthogonal map projected the donor states into the student's coordinates. During training only, the aligned arm added a cosine-distance penalty on the final subject token. The answers-only arm used the same next-token cross-entropy, adapter setup, examples, order and number of steps.

## Teacher-disconnected results

Counts are exact first-token matches. The reworded prompts use one reserved relation-specific template per relation. Previously correct subjects come from a separate pool. Untouched subjects were excluded from alignment and training.

| Model | Reworded / 143 | Taught wording / 143 | Untouched / 1024 | Previously correct / 419 |
|---|---:|---:|---:|---:|
| baseline | 35 | 0 | 378 | 418 |
| answers-7141 | 47 | 35 | 387 | 405 |
| aligned-7141 | 46 | 37 | 388 | 405 |
| answers-7142 | 45 | 33 | 389 | 405 |
| aligned-7142 | 44 | 34 | 389 | 405 |
| answers-7143 | 46 | 35 | 388 | 407 |
| aligned-7143 | 47 | 35 | 388 | 408 |

Re-evaluating the starting student in the test batches gave 0 correct on the originally missed prompts and 418 of 419 on the originally correct prompts. All arms were scored with the identical evaluation batches; screening determined group membership. A fresh process reloaded all six saved adapters and reproduced all 576 sampled next-token predictions.

## Paired comparison

Differences are aligned minus answers-only in percentage points, averaged over the three fixed seeds. Intervals resample subjects with both arms and all three seeds kept together. They describe subject variation conditional on these seeds and templates.

| Outcome | Difference | Paired 95% interval |
|---|---:|---:|
| reworded | -0.23 | -1.17 to +0.47 |
| original | +0.70 | -0.23 to +2.10 |
| untouched | +0.03 | -0.16 to +0.23 |
| retention | +0.08 | +0.00 to +0.24 |

On the 108 rewordings the starting student also missed, correct counts for answers-only were 13, 12, 12 across the three seeds. Aligned counts were 12, 11, 13.

Artifacts include the fixed protocol and inputs, one prediction per prompt per arm and seed, the fitted rotation, the projected training targets, and six reloadable PEFT adapters. Load any adapter with PeftModel.from_pretrained on the exact sibling offline-tutor/tutored-model checkpoint. Single-token factual completion and template paraphrases bound the scope of the comparison.

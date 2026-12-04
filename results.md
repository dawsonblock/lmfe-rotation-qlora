# Trainable rotation with QLoRA

A trainable 128-dimensional orthogonal rotation was inserted at block 13 of the 4-bit NF4 Qwen2.5-1.5B student. The rotation acts in the student’s previously fitted principal-component subspace on every token. It starts as identity and uses a Cayley transform of a learned skew-symmetric matrix. The component and rank-8 QLoRA adapters are trained together on the same 143 corrections. The teacher is disconnected throughout training and evaluation.

The rotation arm optimizes answer cross-entropy plus six times cosine distance between the component output at the subject token and the saved teacher state mapped into the student space. Answers-only omits the component and teacher target. The shuffled arm has the same component and loss but uses a different subject’s target. All arms use the same examples, steps, LoRA initialization and three seeds. The matching map and teacher targets were fitted and captured before this experiment.

| Model | Taught / 143 | Reworded / 143 | Untouched / 1024 | Previously correct / 419 | Fresh / 955 |
|---|---:|---:|---:|---:|---:|
| baseline | 15 | 39 | 365 | 361 | 491 |
| answers-7141 | 38 | 47 | 374 | 376 | 533 |
| rotation-7141 | 52 | 52 | 368 | 372 | 563 |
| shuffled-7141 | 52 | 52 | 367 | 372 | 563 |
| answers-7142 | 39 | 45 | 374 | 376 | 530 |
| rotation-7142 | 51 | 52 | 368 | 374 | 563 |
| shuffled-7142 | 51 | 52 | 368 | 373 | 561 |
| answers-7143 | 36 | 47 | 374 | 376 | 534 |
| rotation-7143 | 52 | 52 | 370 | 373 | 560 |
| shuffled-7143 | 52 | 52 | 372 | 373 | 561 |

Rotation minus each control in percentage points, averaged across three seeds. The interval resamples subjects, conditional on these seeds.

| Outcome | vs answers-only | vs shuffled target |
|---|---:|---:|
| original | +9.79 [+5.36, +14.92] | +0.00 [+0.00, +0.00] |
| reworded | +3.96 [+0.47, +7.69] | +0.00 [+0.00, +0.00] |
| untouched | -0.52 [-1.50, +0.46] | -0.03 [-0.23, +0.13] |
| retention | -0.72 [-2.31, +0.88] | +0.08 [+0.00, +0.24] |
| fresh | +3.11 [+1.92, +4.43] | +0.03 [-0.10, +0.21] |

The rotation remained orthogonal within numerical tolerance and moved away from identity for all seeds. Each saved rotation adapter was reloaded in a fresh model and reproduced 24 predictions per evaluation group. The 955-subject set and the other prompts were examined in earlier experiments, so this is exploratory. Correctness uses first-token exact match. This is a learned transform within the student space inspired by the cross-model map, rather than the Stanford activation-swapping method.

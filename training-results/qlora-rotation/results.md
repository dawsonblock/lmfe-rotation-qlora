# Rotation-assisted QLoRA

The prior tutored Qwen2.5-1.5B student was loaded in double-quantized NF4 with FP16 compute. The frozen Qwen2.5-7B teacher supplied activations for 143 previously verified corrections and was unloaded before training. A rank-128 centered and scaled orthogonal map aligned donor block 13 with freshly collected quantized student block 13 outputs using 1,426 subject-disjoint anchor facts. The aligned arm used cross-entropy plus six times cosine distance to the rotated teacher state. The control used cross-entropy alone. Both arms used the same corrections, order, initial LoRA adapter, 27 updates, three seeds and batch size 16.

| Model | Reworded / 143 | Original / 143 | Untouched / 1024 | Previous correct / 419 | Fresh / 955 |
|---|---:|---:|---:|---:|---:|
| baseline | 39 | 15 | 365 | 361 | 491 |
| answers-7141 | 47 | 38 | 374 | 376 | 533 |
| aligned-7141 | 47 | 38 | 375 | 376 | 534 |
| answers-7142 | 45 | 39 | 374 | 376 | 530 |
| aligned-7142 | 45 | 39 | 374 | 374 | 532 |
| answers-7143 | 47 | 36 | 374 | 376 | 534 |
| aligned-7143 | 46 | 37 | 374 | 375 | 535 |

Differences in percentage points are aligned minus answers only, averaged across seeds. The interval resamples subjects conditional on those seeds.

| Outcome | Difference | 95% interval |
|---|---:|---:|
| reworded | -0.23 | -0.70 to +0.00 |
| original | +0.23 | +0.00 to +0.70 |
| untouched | +0.03 | +0.00 to +0.10 |
| retention | -0.24 | -0.88 to +0.16 |
| fresh | +0.14 | -0.07 to +0.35 |

These examples were selected and evaluated in prior experiments. The 955 subject set remains held out from training, though its earlier reported results make this an exploratory repeat. Correctness uses the first generated token and fixed rewording templates. The prior review-trained FP16 model is a different training and precision condition.

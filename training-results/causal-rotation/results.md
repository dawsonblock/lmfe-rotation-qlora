# Rotation-guided tutoring on student misses

The frozen Qwen2.5-7B teacher and previously tutored FP16 Qwen2.5-1.5B student were tested on 143 previously identified correction candidates. A seeded split reserved 96 candidates for selecting training examples and 47 for the intervention test. Only cases where the teacher still got the reference next token and the student still missed it were eligible. The frozen block-13-to-block-13 rank-128 rotation was fitted in the earlier paired study using 1,426 separate anchor subjects.

The teacher activation for the same subject was rotated and inserted into the final subject-token position. The shuffled control inserted another subject’s rotated vector from the same split. Each count asks whether the next token matches the reference.

| Set | Eligible misses | No swap | Aligned swap | Shuffled swap |
|---|---:|---:|---:|---:|
| train_candidates | 96 | 0 | 20 | 12 |
| heldout_candidates | 47 | 0 | 9 | 7 |

Training used 20 cases where the aligned intervention corrected the student's original answer. The comparison used the same examples and rank-8 LoRA initialization for each matched seed. The answers-only arm optimized the reference token. The aligned arm added six times the cosine distance to the rotated teacher state. Both used the FP16 student, three epochs, and no inserted activation at evaluation time.

| Model | Taught / 20 | Taught reworded / 20 | Held-out / 47 | Held-out reworded / 47 | Fresh / 955 |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 9 | 0 | 11 | 491 |
| answers-7141 | 8 | 10 | 0 | 0 | 490 |
| aligned-7141 | 8 | 10 | 0 | 0 | 490 |
| answers-7142 | 7 | 10 | 1 | 1 | 490 |
| aligned-7142 | 7 | 10 | 1 | 1 | 489 |
| answers-7143 | 8 | 10 | 0 | 0 | 491 |
| aligned-7143 | 8 | 10 | 0 | 0 | 491 |

Differences below are aligned minus answers-only in percentage points, averaged over three seeds. Paired subject bootstrap intervals condition on those seeds.

| Outcome | Difference | 95% interval |
|---|---:|---:|
| train_original | +0.00 | +0.00 to +0.00 |
| train_reworded | +0.00 | +0.00 to +0.00 |
| heldout_original | +0.00 | +0.00 to +0.00 |
| heldout_reworded | +0.00 | +0.00 to +0.00 |
| fresh | -0.03 | -0.10 to +0.00 |

The candidate prompts were previously used in tutoring experiments, and the 955-subject evaluation set was previously inspected. These results are exploratory. Correctness means exact first-token agreement. The shuffled control uses a different subject’s vector and can still share the same answer.

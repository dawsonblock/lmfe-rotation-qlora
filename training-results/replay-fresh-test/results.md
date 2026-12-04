# Fresh-subject evaluation of review tutoring

955 subjects were excluded from all earlier archived input lists and all subjects in the paired tutoring inputs. Both trained conditions were already fixed before these data were evaluated. The baseline and all six adapters use the exact previously tutored checkpoint. Each score requires the reference answer as the first greedy token. This is a same-dataset factual completion test, and model pretraining exposure is unknown.

| Model | Correct / 955 | Retained starting-correct / 491 | Fixed starting-wrong / 464 |
|---|---:|---:|---:|
| starting | 491 | 491 | 0 |
| answers-7141 | 553 | 488 | 65 |
| replay-7141 | 555 | 489 | 66 |
| answers-7142 | 548 | 489 | 59 |
| replay-7142 | 552 | 489 | 63 |
| answers-7143 | 545 | 487 | 58 |
| replay-7143 | 553 | 488 | 65 |

Replay minus answers-only averaged across three matched seeds was +0.49 percentage points, with a paired subject bootstrap 95% interval from +0.03 to +1.01. This interval conditions on these three seeds.

The review condition used twice as many examples per batch at the same update count. This comparison combines the effects of review data and batch composition. Predictions and source-row IDs are included for inspection.

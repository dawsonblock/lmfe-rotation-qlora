# Frozen activation swaps across decoder blocks

All 784 donor–recipient block combinations were evaluated on the same 67 validation swaps. Each centered, scaled orthogonal map was fitted to 228 jointly recalled facts with 227 principal components. Both base models stayed frozen in NF4. A forward hook replaced the recipient's hidden state at the final subject token, and success required the single greedy next token to equal the donor's answer. Block indices start at zero.

## Held-out transfer

The validation winner was **d22-r15**. The held-out pool contained 2715 previously unused subjects. Both models independently recalled 296. Same-relation pairing with different subjects and different answers yielded 293 swaps. A donor is used at most once, while some recipient prompts can be reused. The ratios below describe this set of swaps.

| Pair | Validation hits | Aligned | Shuffled | Random rotation | Self-swap | No swap |
|---|---:|---:|---:|---:|---:|---:|
| d22-r15 | 19 | 47 | 4 | 3 | 83 | 0 |
| d9-r5 | 14 | 60 | 1 | 3 | 84 | 0 |

## Fixed early, middle and late block probes

These block pairs were fixed before validation scores were observed. A separate model load recaptured donor and recipient states on the held-out paired subjects. All counts below use the same held-out pairs. The recipient's own state for the donor subject supplies the self-swap reference.

| Donor → recipient | Aligned | Shuffled | Self-swap | No swap |
|---|---:|---:|---:|---:|
| 1 → 1 | 31 | 7 | 53 | 0 |
| 3 → 7 | 30 | 5 | 87 | 0 |
| 13 → 13 | 50 | 2 | 78 | 0 |
| 17 → 9 | 52 | 2 | 83 | 0 |
| 21 → 21 | 21 | 0 | 42 | 0 |
| 27 → 27 | 0 | 0 | 0 | 0 |

## Reproduction

The evidence archive contains the pinned model revisions, frozen split files, validation predictions for every block pair, eligibility records, selected maps, raw test predictions and verification code. To rerun on a CUDA GPU, stage the pinned Qwen2.5-7B and Qwen2.5-1.5B checkpoints in the working directory as `teacher` and `base` and create `teacher.ready` and `base.ready` when those downloads finish. Run `sweep.py` with the package versions recorded in `out/environment.json`. To run the supplementary replay, run `block_probes.py` once the main experiment has finished and the packaging process has created `manifest.json`, or create that marker after standalone execution. The experiment uses one model pair and single-token factual completions.

## Validation and replay details

The 4 pairs tied for the highest validation count (19/67) were 22 → 15, 25 → 12, 25 → 14, 26 → 12. The preset tie-break favored the lower donor index, then the lower recipient index. Recipient blocks [22, 23, 24, 25, 26, 27] had zero transfers across every donor in validation.

The fitting pool had 229 historical candidates. Under the fresh frozen-model recheck, 228 qualified. The refitted reference therefore uses a slightly different sample and numerical fit from the earlier 9 → 5 map. In the test batching, the unchanged model gave its own expected answer on 292 of 293 prompts. Replacing its subject state with its own cached state retained the unchanged argmax on 292 of those prompts. Neither control transferred a donor answer.

Fresh-state replay at d22-r15 matched 293/293 original aligned next-token predictions and scored 47/293 donor-answer hits.

Fresh-state replay at d9-r5 matched 293/293 original aligned next-token predictions and scored 60/293 donor-answer hits.

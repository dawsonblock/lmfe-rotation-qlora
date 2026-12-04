# Offline tutoring and optional teacher fallback

The validation rule selected the tutored checkpoint. The student decodes eight tokens greedily. The primary factual-recall score requires the continuation to begin with the benchmark reference after whitespace, case-insensitively with a word boundary. The secondary score counts the reference anywhere within eight tokens. These rules measure agreement with the dataset answer on a short factual completion. They can miss synonyms and accept a later contradiction.

## Offline tutor

The student started from the prior standalone Qwen2.5-1.5B checkpoint. Of 2560 new prompts, 308 produced a student miss and a teacher completion beginning with the reference answer. The Qwen2.5-7B base teacher saw six fixed examples from the old training set and used NF4 weights. Training used the dataset-normalized answer tokens for these verified corrections, mixed one-to-one with previously verified examples. A matched control continued training on old examples alone. All training occurred without a teacher loaded.

The 512 validation subjects determined which epoch to retain for each run and whether to select the tutored student. No test subjects entered correction mining, training, demonstrations, checkpoint selection or threshold fitting. Every split excluded subjects used in the earlier experiments. The dataset was CounterFact across 16 relations, and this study used one training seed.

| Model | Starts with reference / 1024 | Reference anywhere within eight tokens |
|---|---:|---:|
| starting | 290 | 388 |
| replay | 291 | 383 |
| tutor | 433 | 485 |
| teacher | 338 | 429 |

The local merged tutored candidate produced the reference first on 432 test prompts. On 128 repeated ARC-Easy multiple-choice items, the starting student scored 116 and the candidate scored 116.

## Optional fallback

The router uses the student's maximum first-token probability. The calibration grid allowed up to 25% of validation prompts to go to the teacher, with zero calls as an option. The selected threshold is 0.000000. Test routing uses only the student's confidence. Reference answers enter the scoring step after predictions. The complete teacher run lets you inspect the cost of replacing every answer. A separate replay generated second answers only on flagged test prompts.

| Second model on the same flagged prompts | Calls | Mistakes fixed | Correct answers lost | Combined test score |
|---|---:|---:|---:|---:|
| 7B teacher with demonstrations | 0 | 0 | 0 | 433 |
| Same student with demonstrations | 0 | 0 | 0 | 433 |

The comparison with the prompted student helps distinguish the benefit of the bigger model from asking the question again with examples. Confidence can vary across devices or quantization settings. The threshold was calibrated on a Colab T4, and ordinarily generated answers can contain additional text.

## Use the selected student

From this directory, with PyTorch and Transformers installed, run the following command. The model and tokenizer load from local files.

```bash
python answer.py "The capital of France is" --student "tutored-model"
```

To enable the measured fallback on a CUDA machine, add `--teacher /path/to/Qwen2.5-7B`. Use the pinned revision in `protocol.json` with bitsandbytes installed. The command loads the teacher only when a request crosses the threshold. Omitting `--teacher` keeps inference student-only.

## Evidence

`summary.json` contains paired gains and losses, correction counts, validation selection, test scores and retention. `out` contains both adapters and the generated results. `conditional-check.json` contains actual rerouted outputs. The complete merged candidate is in `tutored-model`. For reconstruction, use `export_check.py` with the prior standalone model at its recorded path and `out/tutor`. The inference script takes a plain factual completion prompt and does not require a dataset record or reference answer.

## Before tutoring

The starting student's validation-selected gate sent 273 of 1,024 fresh prompts to the teacher. In the conditional replay, this fixed 49 wrong answers and lost 6 correct ones. Retrying the same questions with the starting student and six examples fixed 37 and lost 4.

The highest prespecified threshold allowed in validation would have routed 222 test prompts for the tutored student, fixing 18 and losing 10 when evaluated on saved model outputs. It was not the validation-selected policy.

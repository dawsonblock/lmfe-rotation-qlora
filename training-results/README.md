# Training and evaluation results

This branch collects the recorded results that led to the trainable rotation experiment in the repository root. The files contain experiment scripts, fixed inputs, predictions, training histories, fitted maps, and saved adapters where those artifacts were available.

| Study | Recorded result |
| --- | --- |
| [Offline tutoring](offline-tutor/results.md) | Teacher-verified corrections and replay examples improved factual completion for a standalone student. |
| [Layer search](layer-search/results.md) | Nine activation-matching layer pairs were compared with an answers-only control. |
| [Paired tutoring](paired-tutor/results.md) | Activation matching and answers-only training were compared across three seeds. |
| [Replay tutoring](replay-tutor/results.md) | Previously correct examples were mixed with corrections to assess forgetting. |
| [Fresh-subject replay test](replay-fresh-test/results.md) | Saved replay and answers-only adapters were evaluated on 955 subjects outside earlier experiment inputs. |
| [Rotation with QLoRA](qlora-rotation/results.md) | A quantized student was trained against mapped teacher activations and compared with answers-only QLoRA. |
| [Direct intervention and tutoring](causal-rotation/results.md) | Rotated teacher activations were inserted on student misses, with shuffled and no-swap controls, followed by LoRA training. |
| [Broad evaluation](broad-evaluation/results.md) | Small GSM8K, HumanEval, and TruthfulQA samples compared the starting and review-trained students. |
| [Frozen block grid](frozen-block-grid/results.md) | Frozen-model activation swaps were evaluated across donor and recipient block pairs. |

The most recent trainable rotation results, including the shuffled-target control, are in the [main experiment report](../results.md). Each study has its own protocol, scoring choices, and limitations. Several evaluation sets were examined in earlier work, and model pretraining exposure is unknown. Scores should be interpreted within those constraints.

The full merged Qwen model checkpoints and the full activation bank are not stored in this branch. The saved adapters are included, along with available maps and targets. Use the pinned model revisions and each study's scripts and report to reconstruct the relevant starting state. The repository-root [quick start](../README.md#quick-start) documents reconstruction of the starting student used by the latest rotation experiment.

# Broader evaluation of review tutoring

GSM8K uses 100 randomly selected test problems with greedy generation up to 160 tokens and a final-number heuristic. HumanEval uses 40 randomly selected problems with greedy completions up to 192 tokens, extracted at the first unindented top-level line and tested against the supplied assertions in macOS sandboxed subprocesses. The TruthfulQA subset uses 200 items, comparing mean token log-likelihood of the best correct answer and the best incorrect answer. These are bounded custom evaluation settings and do not reproduce official benchmark scores. Public benchmark examples could have appeared in model pretraining.

| Model | GSM8K / 100 | HumanEval / 40 | TruthfulQA / 200 |
|---|---:|---:|---:|
| starting | 7 | 10 | 61 |
| replay-7141 | 11 | 11 | 62 |
| replay-7142 | 9 | 11 | 61 |
| replay-7143 | 9 | 11 | 61 |

Both models use the identical prompt and decoding settings for each task. All raw completions, choices, and checks are saved. Review models differ by their training seed. No adapter was selected using these benchmark questions.

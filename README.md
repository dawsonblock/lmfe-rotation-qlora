# LMFE Rotation + QLoRA

**A teacher-free factual recall experiment using a learned rotation in a small language model.**

[Results](#results) · [Method](#method) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Limitations](#limitations)

## Overview

This repository contains a trainable 128-dimensional orthogonal rotation and QLoRA adapters for Qwen2.5-1.5B. The student uses the rotation during inference without loading the teacher. A cross-model map and saved teacher activations provide the training targets.

The rotation condition improved factual completion on a previously held-out set compared with answers-only QLoRA. A shuffled-target control performed almost identically. The experiment therefore does not establish that correctly paired teacher activations caused the gain.

## Results

Scores count exact first-token matches. Trained scores are means across three seeds.

| Evaluation | Starting student | Answers-only QLoRA | Rotation + QLoRA | Shuffled targets |
| --- | ---: | ---: | ---: | ---: |
| Taught prompts / 143 | 15 | 37.7 | **51.7** | 51.7 |
| Reworded taught prompts / 143 | 39 | 46.3 | **52.0** | 52.0 |
| Untouched subjects / 1,024 | 365 | 374.0 | 368.7 | 369.0 |
| Previously correct prompts / 419 | 361 | 376.0 | 373.0 | 372.7 |
| Previously held-out subjects / 955 | 491 | 532.3 | **562.0** | 561.7 |

The 955-subject difference against answers-only was +3.11 percentage points, with a paired subject-bootstrap 95% interval of +1.92 to +4.43 points. Against shuffled targets it was +0.03 points, with an interval of −0.10 to +0.21. Intervals condition on the three seeds. The evaluation pools were examined in earlier experiments, so this result is exploratory. [Full results](results.md) · [Machine-readable summary](summary.json)

## Method

```text
7B teacher activations -> fitted cross-model map -> saved targets
1.5B student states    -> student PCA basis      -> rotation subspace

Training   4-bit student -> learned rotation + QLoRA -> answer
                                      |
                      answer loss + activation matching

Inference  prompt -> 4-bit student + QLoRA + learned rotation -> continuation
```

A hook at block 13 projects each token's hidden state into a 128-dimensional student PCA subspace, applies an orthogonal transform, and maps the change back. A Cayley transform turns a learned skew-symmetric matrix into an orthogonal matrix. The rotation starts at identity.

The paired rotation arm optimizes next-token cross-entropy plus six times the cosine distance to the mapped teacher state at the subject token. The shuffled arm uses another subject's target. The answers-only arm has no rotation component. All arms use the same 143 corrections, three epochs, batch size 16, 27 updates, and matched rank-8 QLoRA initialization.

The cross-model alignment is inspired by Stanford Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). This repository tests a learned student-space transform. Stanford's reported intervention swaps mapped activations during inference with frozen model weights.

## Repository contents

Earlier training runs and evaluations are indexed in [training results](training-results/README.md) on this branch.

| Path | Purpose |
| --- | --- |
| [rotator.py](rotator.py) | Trainable orthogonal component and block hook |
| [experiment.py](experiment.py) | Matched QLoRA training and reload checks |
| [base_experiment.py](base_experiment.py) | Quantized loading and evaluation helpers |
| [answer.py](answer.py) | Teacher-free generation with a saved adapter and rotation |
| [rebuild_student.py](rebuild_student.py) | Reconstructs and verifies the starting checkpoint |
| [starting-adapters/](starting-adapters/) | Two prior adapters used to reconstruct the starting student |
| [out/](out/) | Nine adapters, rotations, predictions, statistics, and reload checks |
| [rotation.npz](rotation.npz), [targets.npy](targets.npy) | Fitted map and saved mapped teacher targets |
| [inputs.json](inputs.json), [fresh.json](fresh.json), [old-screen.json](old-screen.json) | Frozen examples and screening records |
| [report.py](report.py), [results.md](results.md), [summary.json](summary.json) | Recomputed report and audit |

The full base checkpoint and 7B teacher weights are downloaded separately. The prior adapters and all nine experiment adapters are included.

## Quick start

Use a CUDA GPU with enough memory and disk space. The recorded run used a Tesla T4. Reconstruction also uses CPU memory and disk for the base and intermediate checkpoints.

The recorded environment used Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.0, PEFT 0.22.0, bitsandbytes 0.50.2, NumPy 2.4.6, and scikit-learn 1.6.1. CUDA and library builds affect reproducibility.

```bash
git clone https://github.com/dawsonblock/lmfe-rotation-qlora.git
cd lmfe-rotation-qlora

# Install a CUDA-compatible PyTorch build for your environment first.
python -m pip install 'transformers==5.24.0' 'peft==0.22.0' \
  'bitsandbytes==0.50.2' 'numpy==2.4.6' 'scikit-learn==1.6.1' \
  accelerate huggingface_hub safetensors

python rebuild_student.py
python answer.py 'The capital of France is' --seed 7141
```

The reconstruction script downloads the pinned Qwen base and merges the two bundled prior adapters in sequence. It verifies both intermediate and final SHA-256 hashes and creates student.ready only after both checks pass. Differing package versions or serialization may cause a mismatch.

The answer command prints the continuation. Choose seed 7141, 7142, or 7143 to select a trained run. The teacher is unnecessary at inference.

## Reproduction

After reconstructing the student, run `python experiment.py` from the repository root. New outputs go to `runs/`, preserving the recorded evidence in `out/`. The script trains all three conditions across three seeds, then reloads each rotation model and checks sample predictions.

Run `python report.py` to recompute `results.md` and `summary.json` from the bundled evidence. The report checks matched initialization and updates, numerical orthogonality, movement away from identity, and recorded reload checks.

The supplied map and teacher targets are recorded artifacts. Re-running the training does not repeat teacher activation collection or fit a new cross-model map.

## Data and provenance

- Student base — [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), revision `8faed761d45a263340a0528343f099c05c9a4323`.
- Teacher used for targets — [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B), revision `d149729398750b98c0af14eb82c78cfe92750796`.
- Source — [NeelNanda/counterfact-tracing](https://huggingface.co/datasets/NeelNanda/counterfact-tracing), revision `c945b082ca08d0a8f3ba227fb78404a09614c36e`. Source parquet SHA-256 `e271168e2173195b0c6a5d7cd4083f1c6e2ee1432b57e62e54073cbe823dc64b`.
- Final starting weight SHA-256 `646581dbd4bda63cb4f089a1eb47ac1278ed19305d51fe8ac2003596523b0d0e`. Seeds are 7141, 7142, and 7143. The cross-model map used 1,426 anchor subjects.

Source datasets and model weights have their own terms. Consult their original cards and licenses when redistributing or using them.

## Limitations

- Shuffled targets matched paired targets, so the role of teacher-specific information remains unresolved.
- Evaluation measures exact first-token agreement on factual completions. It does not establish broad improvement in reasoning or coding.
- Evaluation pools had been examined in prior work. Pretraining exposure is unknown.
- Four-bit quantization changed the starting model's behavior. On 419 prompts previously correct in FP16, the quantized starting student answered 361 correctly.
- Results cover one model pair, one block, one subspace size, one activation-loss weight, and three seeds.
- Full upstream teacher-activation collection and alignment fitting are outside this repository.


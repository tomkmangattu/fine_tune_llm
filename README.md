# Fine-tuning Llama 3.2 with Unsloth

This repository experiments with fine-tuning **Llama 3.2 3B Instruct** for math and reasoning-style question answering using **4-bit QLoRA** and Unsloth.

- [`fine-tune-llm-2.ipynb`](fine-tune-llm-2.ipynb) — Kaggle implementation with the latest run setup, train/evaluation split, checkpointing, and before/after samples.
- [`fine_tune_llm.ipynb`](fine_tune_llm.ipynb) — Original Google Colab implementation with a fixed 60-step training run.

## Kaggle fine-tuning run

Open [`fine-tune-llm-2.ipynb`](fine-tune-llm-2.ipynb) in Kaggle and enable an internet connection and GPU accelerator.

The notebook:

1. Installs Unsloth and loads [`unsloth/Llama-3.2-3B-Instruct`](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct) in 4-bit mode.
2. Uses a 2,048-token maximum sequence length and a reflective system prompt containing the problem.
3. Runs baseline tests before training for a character-counting prompt and a bat-and-ball arithmetic problem.
4. Adds LoRA adapters to the query, key, value, output, gate, up, and down projection modules.
5. Loads the training split of [`ServiceNow-AI/R1-Distill-SFT`, revision `v0`](https://huggingface.co/datasets/ServiceNow-AI/R1-Distill-SFT).
6. Formats each example with the problem, reannotated reasoning, and solution fields.
7. Creates a 1% held-out test split and fine-tunes the model with TRL's `SFTTrainer`.
8. Saves checkpoints, restores the checkpoint with the lowest `eval_loss`, and generates post-training samples.

The LoRA configuration uses rank 16, alpha 16, no dropout, gradient checkpointing, the `unsloth` backend, and seed 3407.

## Training configuration

The notebook switches between interactive and batch Kaggle runs:

| Setting | Interactive run | Batch run |
|---|---:|---:|
| Training examples | 160 | 8,000 |
| Evaluation examples | 16 | 200 |
| Evaluation/checkpoint interval | 10 steps | 100 steps |
| Warmup steps | 2 | 30 |
| Epochs | 1 | 1 |

Both modes use:

- Per-device train batch size: 2
- Gradient accumulation: 4
- Effective batch size: 8 on one GPU
- Learning rate: `2e-4`
- Linear learning-rate scheduler
- AdamW 8-bit optimizer
- Weight decay: `0.01`
- Seed: `3407`
- Padding-free packing: enabled by Unsloth
- Log/evaluate on steps
- Save the latest three checkpoints
- Load the best checkpoint according to `eval_loss`

The saved Kaggle run used a Tesla T4 with **160 training examples**, **1 epoch**, and **20 steps**. The recorded training and validation losses were:

| Step | Training loss | Validation loss |
|---:|---:|---:|
| 10 | 0.656289 | 0.643685 |
| 20 | 0.587543 | 0.586401 |

The post-training bat-and-ball response correctly solved the equation and found that the ball costs `$0.05`; the character-count response was also less confused but still not perfectly expressed. These are qualitative, limited-run observations, not a systematic benchmark.

## Original Colab run

The original [`fine_tune_llm.ipynb`](fine_tune_llm.ipynb) notebook fixes the training run at 60 steps and does not use a separate evaluation split. It uses:

- 2,048-token maximum sequence length
- 4-bit loading
- LoRA rank 16
- Effective batch size 8
- Learning rate `2e-4`
- 5 warmup steps
- AdamW 8-bit optimizer
- Linear learning-rate scheduler

Open it in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomkmangattu/fine_tune_llm/blob/main/fine_tune_llm.ipynb)

## Notes and limitations

- Kaggle mode is determined from `KAGGLE_KERNEL_RUN_TYPE`: interactive runs use the small smoke-test sizes, while batch runs use the larger sizes.
- The current Kaggle notebook saves checkpoints under `outputs/`; it does not merge the LoRA adapters or export a standalone fine-tuned model.
- The Kaggle batch branch currently constructs `eval_dataset` with `range(n_train)` rather than `range(n_eval)`. With the declared 8,000-example batch size, this may request more rows than the 1% held-out split contains. The interactive run was verified successfully.
- Follow the licenses and access requirements for Llama 3.2 and the R1-Distill-SFT dataset.

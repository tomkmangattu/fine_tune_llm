# Fine-tuning Llama 3.2 with Unsloth

This repository contains a Google Colab notebook that fine-tunes **Llama 3.2 3B Instruct** for math and reasoning-style question answering using **4-bit QLoRA** and Unsloth.

[Open `fine_tune_llm.ipynb` in Google Colab](https://colab.research.google.com/github/tomkmangattu/fine_tune_llm/blob/main/fine_tune_llm.ipynb)

## What the notebook does

1. Installs Unsloth and loads `unsloth/Llama-3.2-3B-Instruct` in 4-bit mode with a 2,048-token maximum sequence length.
2. Runs baseline generation examples, including a character-count question and a multi-step arithmetic question.
3. Adds LoRA adapters (rank 16) to the attention and MLP projection layers.
4. Loads the training split of [`ServiceNow-AI/R1-Distill-SFT`](https://huggingface.co/datasets/ServiceNow-AI/R1-Distill-SFT), formats its problem, reasoning, and solution fields into prompts, and fine-tunes with TRL's `SFTTrainer`.
5. Generates another sample response after training.

The current training configuration uses 60 steps, a per-device batch size of 2, gradient accumulation of 4 (effective batch size 8 on one GPU), and a learning rate of `2e-4`.

## Run it

Open the notebook in Colab, select a CUDA-enabled GPU runtime, and run the cells in order. The notebook installs Unsloth (including its latest GitHub version) and loads the model and dataset from Hugging Face, so an internet-connected runtime and sufficient GPU memory are required. Follow the model and dataset licenses and access requirements.

## Current scope

This is an experimental notebook, not a packaged training pipeline. It demonstrates sample generation before and after a short training run; it does not include a systematic benchmark or a cell to save/export the fine-tuned adapter or model. The resulting trained weights exist only in the active runtime unless you add a save/export step.

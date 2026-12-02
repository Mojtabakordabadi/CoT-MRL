# CoT-MRL: Adaptive Episodic Memory Reinforcement Learning for Mathematical Reasoning in Small Language Models


This repository contains the official implementation of the CoT-MRL method proposed in our paper.

CoT-MRL is a memory-augmented reinforcement learning framework that integrates Chain-of-Thought reasoning, episodic memory, and adaptive reward weighting to improve mathematical reasoning in small language models.

## Experimental Models and Datasets

We conducted experiments using the following three instruction-tuned language models:

Qwen2.5-0.5B-Instruct

Llama-3.2-1B-Instruct

Falcon3-1B-Instruct

All three models were trained on the GSM8K training set and evaluated on:

GSM8K test set (in-domain evaluation)
MATH-500 test set (out-of-domain evaluation)   

# Dataset Links

- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- MATH-500: https://huggingface.co/datasets/HuggingFaceH4/MATH-500


## Repository Contents

- `memory.py`: Implements CoT-aware episodic memory and clustering.
- `rewards.py`: Implements reward functions and adaptive meta-weight learning.
- `train.py`: Implements the GRPO-based training procedure.
- `run_eval.py`: Runs model evaluation using LightEval and vLLM.
- `evaluate.py`: Defines custom evaluation tasks and metrics.

## Training

Example command:

```bash
python train.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --dataset gsm8k \
    --epochs 1 \
    --seed 2025 \
    --bs 1 \
    --gc 8 \
    --max_len 300 \
    --output ./outputs
```

## Evaluation

Evaluation uses LightEval-style extractive matching.

```bash
python run_eval.py \
    --task=gsm8k \
    --model_name=path/to/model/
```




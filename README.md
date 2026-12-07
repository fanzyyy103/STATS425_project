# Does the Judge Change the Score?

Course project on judge sensitivity in [DeepResearch Bench](https://arxiv.org/abs/2506.11763). We study how the choice of LLM judge affects RACE scores when tasks, reports, references, and evaluation criteria are held fixed.

## Experiments

- Compare multiple LLM judges on the same research reports, including score variation and ranking stability.
- Fine-tune a Qwen3-1.7B judge and evaluate it on held-out reports.

## Qwen3-1.7B training

[Open the Qwen3-1.7B training notebook](qwen3_1_7b.ipynb) for the fine-tuning and evaluation workflow.

## Repository contents

- `qwen3_1_7b.ipynb` — Qwen3-1.7B training and evaluation
- `results_*` — judge evaluation outputs
- `exp_*.py` and `*-race-judge.py` — experiment and analysis scripts

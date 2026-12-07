# Does the Judge Change the Score?

Course project on judge sensitivity in [DeepResearch Bench](https://arxiv.org/abs/2506.11763). We study how the choice of LLM judge affects RACE scores when tasks, reports, references, and evaluation criteria are held fixed.

## Experiments

- Compare multiple LLM judges on the same research reports, including score variation and ranking stability.
- Fine-tune a Qwen3-1.7B judge and evaluate it on held-out reports.

## Qwen3-1.7B training

[Open the Qwen3-1.7B training notebook](qwen3_1_7b.ipynb) for the fine-tuning and evaluation workflow.
<a href="https://colab.research.google.com/drive/1r4AEZ9AqndsNu3u0SszEEABjmM5Fr90b">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the official-reference rerun in Colab">
</a>

## Repository contents

- `STATS425_Qwen_GPT55_RACE_official_reference/` — official-reference Qwen results used in the final report
- `qwen3_1_7b.ipynb` — original Qwen3-1.7B training and evaluation notebook
- `results_*/` — off-the-shelf judge evaluation outputs
- `exp_*.py` and `*-race-judge.py` — experiment and analysis scripts

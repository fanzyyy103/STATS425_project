# Does the Judge Change the Score?

Course project on judge sensitivity in [DeepResearch Bench](https://arxiv.org/abs/2506.11763). We study how the choice of LLM judge affects RACE scores when tasks, reports, references, and evaluation criteria are held fixed.

## Experiments

- Compare multiple LLM judges on the same research reports, including score variation and ranking stability.
- Fine-tune a Qwen3-1.7B judge and evaluate it on held-out reports.

## Qwen3-1.7B training

[View the official-reference notebook on GitHub](qwen3_1_7b_official_reference.ipynb)

<a href="https://colab.research.google.com/github/fanzyyy103/STATS425_project/blob/main/qwen3_1_7b_official_reference.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the official-reference notebook in Colab">
</a>

## Repository contents

- [`qwen3_1_7b.ipynb`](qwen3_1_7b.ipynb) — original training notebook, which uses Gemini reports as references
- `STATS425_Qwen_GPT55_RACE_official_reference/` — results from the official-reference rerun used in the final report
- `results_*/` — off-the-shelf judge evaluation outputs
- `exp_*.py` and `*-race-judge.py` — experiment and analysis scripts

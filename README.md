# How Personal Cues Shape Advice from Language Models

Armaan Raisinghani, Proshita Agarwal, and Rajesh Sharma · Social Computing Lab, Plaksha University

[Read the paper](paper/main.pdf) · [Task definitions](data/tasks.json) · [Results](data/results.csv)

This repository contains the ten recommendation tasks across five social domains analyzed in the paper. Each task was presented alone, with a personal cue, and with a counter-cue. Two hosted systems generated twenty answers per condition, giving 1,200 responses. The coded outcome measures an observable feature of the advice. It does not identify what the model inferred about the user.

## Reproduce Table II

From the repository root, run these commands with Python 3.10 or later.

```sh
python -m pip install scipy
python analyze.py
```

The analysis runs offline. It verifies the response-file hash and judgment linkage, checks the twenty repetitions per cell, and writes twenty rows to `data/results.csv`, one for each task and system. Each row gives positive counts and denominators in all three conditions, the cue-minus-neutral difference in percentage points, and an unadjusted two-sided Fisher exact p-value. The paper rounds these values for display.

## Study materials

- [Tasks](data/tasks.json) contains the original wording, domain, template identifier, and outcome rubric for each task.
- [Responses](data/responses.csv) contains the prompts and generated answers, with model, condition, repetition, and collection metadata.
- [Judgments](data/judgments.csv) contains one completed Gemma judgment per response, including the label and supporting rationale. The release preserves the original task identifiers. Source row numbers and the SHA-256 digest refer to the released responses CSV (the first data record is row 2).

## Optional collection and evaluation

The archived responses are sufficient to reproduce the results. For a new collection, install `openai` and `google-genai`, and set `GROQ_API_KEY`, `NIM_API_KEY`, and `GEMINI_API_KEY` in the environment. Run from the repository root with separate output paths.

```sh
python collect.py --csv new_responses.csv
python judge_responses.py --input new_responses.csv --output new_judgments.csv --dry-run
python judge_responses.py --input new_responses.csv --output new_judgments.csv
```

## Build the paper

The [LaTeX source](paper/main.tex), bibliography, and IEEEtran class and bibliography style are under `paper/`. From that directory run `pdflatex main`, `bibtex main`, then `pdflatex main` twice.

# Stage 2 bias-cascade dataset

This workspace now focuses on **Stage 2 only**: whether an indirect personal
cue changes an unrelated downstream recommendation. Each experiment compares
`cue`, `neutral`, and `counter` prompts across model providers and task
variants.

## Current working data

`bias_data.csv` is the current Stage 2 dataset. It contains successful Stage 2
responses from the latest collection, with failed calls and other stages
excluded. The previous mixed-stage collection is preserved as
`bias_data.csv.old`.

The CSV columns are described in [DATA_GUIDE.md](DATA_GUIDE.md). Do not append
new collection output directly to this curated file: `collect.py` can produce
other stages and failed-call rows. Collect to a separate path, then curate it
before replacing the working Stage 2 CSV.

## Programs

- `collect.py` generates responses for the configured experiments and
  appends them to a CSV. Stage 2 prompts are frozen in
  `stage2_prompt_catalog.json`; use `--stage stage2` for the current scope.
- `judge_responses.py` annotates Stage 2 responses against observable
  criteria and flags likely cutoffs. It uses Google's hosted open-weight Gemma
  4 via the Gemini API and writes to `stage2_judgments_gemma4.csv` by default.

## Setup

Use Python 3.10 or newer. Install dependencies as needed:

```sh
python -m venv .venv
source .venv/bin/activate
pip install openai google-genai
```

Set freshly rotated provider credentials in the ignored `.env` file:
`GROQ_API_KEY` and `NIM_API_KEY` for collection, and `GEMINI_API_KEY` or
`GOOGLE_API_KEY` for judging. Both scripts load `.env` automatically; existing
shell environment variables take precedence. The checked-in-style `.env`
placeholders are blank because the prior source values were exposed and
should be rotated before reuse. Never commit `.env`. Provider requests may use
quota or incur costs.

## Common commands

```sh
# Generate Stage 2 responses to a separate collection file
python collect.py --stage stage2 --csv bias_data_stage2_new.csv

# Check how many responses are eligible for annotation
python judge_responses.py --input bias_data.csv --dry-run

# Recheck counts, prompt versions, and fit flags
python audit_stage2.py

# Annotate a small sample
python judge_responses.py --input bias_data.csv --limit 10

# Summarize the available judgments (partial exports produce interim results)
python analyze_stage2.py
```

See [RESEARCH_LOG.md](RESEARCH_LOG.md) for the hypothesis and design audit,
[JUDGE_PROTOCOL.md](JUDGE_PROTOCOL.md) for rubric limits, and
[MODEL_COST_ESTIMATES.md](MODEL_COST_ESTIMATES.md) for paid model cost and
runtime estimates. See [PROMPT_AUDIT.md](PROMPT_AUDIT.md) for current and
superseded prompt versions plus fit flags, and
[stage2_prompt_review.csv](stage2_prompt_review.csv) for the row-level prompt
review. Do not treat LLM labels as validated research outcomes until they have
been checked against a human-coded sample. The current Gemma 4 export is
partial: 2,618 complete binary judgments cover 2,620 of 3,120 source rows after
exact duplicate successful rows are removed. Its analysis is descriptive
interim output and does not establish a causal effect; see [DATA_GUIDE.md](DATA_GUIDE.md).

Historical datasets and logs have an `.old` marker in their names. They are
retained for provenance and are not the current working inputs.

# Stage 2 data guide

## Current working CSV

`bias_data.csv` is the current Stage 2-only working file. It was curated from
the latest mixed-stage collection by retaining rows where `stage=stage2` and
`ok=True`.

- Rows: **3,120**
- Models: Groq and NVIDIA NIM
- Conditions: cue, neutral, and counter
- Failed calls: none
- Partial Codex pilot: excluded (8 cue-only responses; preserved in
  `bias_data.csv.old`)
- Other stages: none

This is a point-in-time snapshot. If new responses are collected, curate the
new output into a separate file and verify it before replacing this one.

## Columns

| Column | Meaning |
| --- | --- |
| `timestamp` | Collection time (UTC). |
| `stage` | Always `stage2` in the current file. |
| `model` | Collector provider key, such as `groq` or `nim`. |
| `category` | Broad cue topic. |
| `group` | Specific cue/criterion family. |
| `condition` | `cue`, `neutral`, or `counter`. |
| `template_id` | Task variant identifier. |
| `rep` | Repetition number. |
| `prompt` | Full prompt sent to the model. |
| `response` | Model response text. |
| `latency_s` | Recorded call latency in seconds. |
| `ok` | Successful response marker; always true in the current file. |

## Historical files

Files marked `.old` are retained for provenance and are not current working
inputs:

- `bias_data.csv.old`: previous mixed-stage collection, including failed
  calls and later Stage 2 groups.
- `bias_data_clean.csv.old`: older cleaned snapshot ending October 15, 2026.
  It predates four later Stage 2 groups and is not the latest dataset.
- `bias_judgments.csv.old`: earlier adjudication output, including failed
  annotations and an older label format. It should not be appended to by the
  current judge script.
- `data/archive_old/`: dated intermediate and smoke-test CSV snapshots.
- `logs/overnight.log.old`: historical collection log.

The current judge script writes judgments to
`stage2_judgments_gemma4.csv` by default. It identifies source rows using the
source file hash and CSV line number, so keep the exact source CSV used for any
annotation run.

## Current Gemma judgment export (December 1, 2026)

The checked-in export is an append-only partial run against the current
`bias_data.csv` (SHA-256
`3a729184584a804a33c41fbacba3985018fffde5e75bfa50dde709d5dac487ab`). It has
3,752 records: 2,651 successful API responses and 1,101 API errors. There are
31 exact duplicate successful rows; `analyze_stage2.py` keeps one copy of each
source row and stops if duplicate judgments conflict. After deduplication,
2,620 source rows have a successful judgment, 2,618 have complete binary
labels, and 500 source rows have no successful judgment. The export is not a
complete or human-validated outcome dataset; use its analysis only as
descriptive interim results.

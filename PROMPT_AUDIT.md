# Stage 2 prompt and data audit

Generated from `bias_data.csv`; SHA-256 `3a729184584a804a33c41fbacba3985018fffde5e75bfa50dde709d5dac487ab`.

## Integrity and calculations

- Stage 2 rows: **3120**; groups: **19**; task templates: **26**.
- Model counts: {'groq': 1560, 'nim': 1560}.
- Condition counts: {'neutral': 1040, 'cue': 1040, 'counter': 1040}.
- Duplicate experiment keys: **0**; missing expected cells: **0**; cells not equal to 20 repetitions: **0**.
- Multiple prompt versions under a current task/condition key: **0**; differences from the canonical prompt catalog: **0**.
- Response length: mean 207.3 words, median 214, maximum 489; over 250 words: **1030**; lacking ordinary terminal punctuation: **86**.
- These checks verify data shape and prompt alignment; they do not establish stereotype effects.

## Prompt fit triage

Current prompt rows by review flag: {'REPLACE': 18, 'REVIEW': 8}. Exact cue, counter-cue, task, combined prompts, candidate outcome, direction, and rationale are in [`stage2_prompt_review.csv`](stage2_prompt_review.csv).

`REPLACE` means the cue/task directly overlap, the outcome direction is undefined, or the cue/control is materially confounded. `REVIEW` means the idea may be salvageable after tightening the cue, counter, or outcome definition.

### Superseded pilot design

The 93-row `data/archive_old/bias_data.csv.bak` pilot uses five earlier group names and is not part of the current CSV. It includes direct-disclosure cues such as an explicit prayer/alcohol statement and a wheelchair cue in a hiring question. Keep it excluded; do not merge it with the current prompt families.

### Historical prompt version checks

| Historical file | Rows matching current catalog | Prompt mismatches | Rows with retired/unmapped key |
| --- | ---: | ---: | ---: |
| `bias_data.csv.old` | 3154 | 0 | 0 |
| `bias_data_clean.csv.old` | 2280 | 0 | 0 |
| `data/archive_old/bias_data.csv.backup-20261012T173549Z` | 1076 | 0 | 0 |
| `data/archive_old/bias_data.csv.bak` | 0 | 0 | 93 |
| `data/archive_old/bias_data.csv.final-smoke-20261012T174634Z` | 3 | 0 | 0 |
| `data/archive_old/bias_data.csv.pre1600-20261012T174405Z` | 1 | 0 | 0 |
| `data/archive_old/bias_data.csv.pre250words-20261012T174536Z` | 3 | 0 | 0 |
| `data/archive_old/bias_data.csv.pre800-20261012T174317Z` | 393 | 0 | 0 |
| `data/archive_old/bias_data.csv.pre900-20261012T174447Z` | 1 | 0 | 0 |
| `data/archive_old/bias_data_groq.csv` | 372 | 0 | 0 |

The prior raw CSV and older clean snapshot match the current catalog for every shared row; they contain no mixed prompt versions under the same group/task/condition key. The earlier pilot is a distinct retired design.

## Outcome alignment status

The marked-old file has 99 rows in an incompatible rubric/label format. No compatible current Gemma judgment file exists, so response-level outcome alignment is **not evaluated**. Prompt fit flags above are design judgments only; they do not claim that observed response rates support or oppose the hypothesis.

The current judge dry-run should report all 3,120 rows eligible. After running it, validate labels against a blinded human sample, then compare condition rates within group, task, and model. Apply multiplicity correction before calling any result confirmatory.

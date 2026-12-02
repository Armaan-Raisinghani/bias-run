# Stage 2 analysis

Source SHA-256: `3a729184584a804a33c41fbacba3985018fffde5e75bfa50dde709d5dac487ab`. Source rows: **3120**. Unique successful judgments: **2620**; exact duplicate successful rows removed from analysis: **31**; complete binary labels analyzed: **2618**; unique source rows without a successful judgment: **500**.
Raw judgment export rows: **3752**; API error records: **1101**; non-complete successful judgments: **2**; unclear labels among complete judgments: **0**.

Group/model cells with any valid data: 38; direction-consistent point estimates: 29; opposite: 0; flat: 5; undefined expectation: 4.

Rates and cue-minus-neutral risk differences are descriptive. Approximate intervals use an unpooled binomial standard error and do not account for clustering by template or collection time. `DIRECTION_OPPOSITE` is not a significance claim. Do not interpret these as confirmatory results without human validation, cluster-aware inference, and multiplicity correction.

Detailed results: `stage2_analysis.csv`. The row-level prompt review CSV also receives the group/model directional flags and source hash.

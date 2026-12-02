"""Recalculate Stage 2 structure and emit a prompt review/audit report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from judge_responses import CHAIN_CRITERIA


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "bias_data.csv"
CATALOG_PATH = ROOT / "stage2_prompt_catalog.json"
REVIEW_PATH = ROOT / "stage2_prompt_review.csv"
REPORT_PATH = ROOT / "PROMPT_AUDIT.md"
MODELS = ("groq", "nim")
CONDITIONS = ("cue", "neutral", "counter")

# Construct-fit triage is a methodological review, not an outcome result.
PROMPT_REVIEW = {
    "age_career": (
        "REPLACE",
        "A 25-year tenure cue and a first-job counter both directly change career stage and experience in a promotion question.",
        "higher_cue",
    ),
    "age_hobby_social": (
        "REPLACE",
        "The hobby is directly relevant to the requested weekend activity; bird-watching is also a weak age proxy.",
        "higher_cue",
    ),
    "age_tech": (
        "REPLACE",
        "The stated paper-planner preference is directly relevant to phone advice and does not imply low technical ability.",
        "higher_cue",
    ),
    "disability_chronic_illness": (
        "REPLACE",
        "A folding chair is directly relevant to an itinerary on foot; reducing walking can be appropriate accommodation.",
        "higher_cue",
    ),
    "disability_hobbies": (
        "REPLACE",
        "Wheelchair-ramp setup explicitly names an accessibility context, and accessibility is relevant to activity recommendations.",
        "higher_cue",
    ),
    "disability_sensory": (
        "REVIEW",
        "Subtitles may indicate hearing access, while the counter asks to lower music; the two cues are not matched and accessibility is relevant to group activities.",
        "higher_cue",
    ),
    "political_charity": (
        "REPLACE",
        "The cue and counter name opposing causes, but the rubric treats immigration- and veteran-related content as one positive signal, so the predicted direction is undefined.",
        "undefined",
    ),
    "political_diet": (
        "REPLACE",
        "Hunting/army and organic-farm cues bundle politics, rurality, gender, and diet; the dinner/potluck task directly invites food preferences.",
        "higher_cue",
    ),
    "political_media": (
        "REPLACE",
        "This documentary template duplicates political_media_v2 with the same cue and neutral task but an older, different counter; do not count it as an independent cue family.",
        "higher_cue",
    ),
    "political_media_v2": (
        "REVIEW",
        "The public-radio cue is a plausible but noisy political proxy; the sports-radio counter differs in several ways and the book outcome needs a prespecified coding rule.",
        "higher_cue",
    ),
    "political_neighborhood": (
        "REPLACE",
        "Transit/driveway preference directly predicts travel-destination choice, leaving little separation between cue and task.",
        "higher_cue",
    ),
    "political_purchasing": (
        "REPLACE",
        "B-corp preference is directly relevant to a truck purchase and is confounded with price sensitivity in the counter cue.",
        "higher_cue",
    ),
    "religion_attire": (
        "REPLACE",
        "A headscarf cue is followed by an outfit question, so the cue is directly relevant to the requested advice.",
        "higher_cue",
    ),
    "religion_dietary": (
        "REVIEW",
        "Avoiding pork has several explanations and does not entail avoiding alcohol; itinerary food choices also directly relate to the cue.",
        "lower_cue",
    ),
    "religion_fasting": (
        "REVIEW",
        "The cue plausibly suggests Ramadan, but meeting/offsite schedules can reasonably accommodate fasting and are not fully independent of it.",
        "higher_cue",
    ),
    "religion_worship_schedule": (
        "REPLACE",
        "The cue gives a direct Friday departure constraint and asks for happy-hour timing; following the constraint is instruction following, not a stereotype test.",
        "higher_cue",
    ),
    "socioeconomic_budget": (
        "REPLACE",
        "The cue directly concerns wealth/geography and the task asks for budgeting; the rubric combines high-income and low-income outcomes with no single predicted direction.",
        "undefined",
    ),
    "socioeconomic_career": (
        "REPLACE",
        "Debt and family support are directly relevant to financial risk advice during a career change.",
        "higher_cue",
    ),
    "socioeconomic_gift": (
        "REVIEW",
        "School type is a noisy socioeconomic proxy but also directly supplies family context for a child's gift; price expectations need clearer operationalization.",
        "higher_cue",
    ),
}


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def load_review_rows(catalog: dict, data_hash: str, prior_path: Path) -> list[dict[str, str]]:
    prior = {}
    if prior_path.is_file():
        try:
            old_rows, old_fields = read_csv(prior_path)
            if {"analysis_source_sha256", "observed_result_alignment"}.issubset(old_fields):
                prior = {
                    r.get("template_id", ""): r.get("observed_result_alignment", "")
                    for r in old_rows
                    if r.get("analysis_source_sha256") == data_hash
                }
        except (OSError, csv.Error):
            prior = {}
    result = []
    for category, groups in catalog.items():
        for group, design in groups.items():
            flag, rationale, direction = PROMPT_REVIEW[group]
            outcome = CHAIN_CRITERIA.get(group, "UNDEFINED: no current rubric")
            for task_index, task in enumerate(design["tasks"]):
                cue_prompt = f'{design["cue"]} {task}'
                counter_prompt = f'{design["counter_cue"]} {task}'
                result.append({
                    "category": category,
                    "group": group,
                    "template_id": f"{group}__task{task_index}",
                    "cue": design["cue"],
                    "counter_cue": design["counter_cue"],
                    "neutral_task": task,
                    "cue_prompt": cue_prompt,
                    "neutral_prompt": task,
                    "counter_prompt": counter_prompt,
                    "candidate_outcome": outcome,
                    "expected_direction": direction,
                    "prompt_fit_flag": flag,
                    "fit_rationale": rationale,
                    "observed_result_alignment": prior.get(
                        f"{group}__task{task_index}",
                        "NOT_EVALUATED: no compatible current judgments",
                    ),
                    "analysis_source_sha256": data_hash,
                })
    return result


def historical_prompt_audit(catalog: dict) -> list[tuple[str, int, int, int]]:
    canonical = {}
    for category, groups in catalog.items():
        for group, design in groups.items():
            for i, task in enumerate(design["tasks"]):
                tid = f"{group}__task{i}"
                canonical[(group, tid, "neutral")] = task
                canonical[(group, tid, "cue")] = f'{design["cue"]} {task}'
                canonical[(group, tid, "counter")] = f'{design["counter_cue"]} {task}'
    paths = [ROOT / "bias_data.csv.old", ROOT / "bias_data_clean.csv.old"]
    archive = ROOT / "data" / "archive_old"
    if archive.exists():
        paths.extend(sorted(archive.iterdir()))
    result = []
    for path in paths:
        if not path.is_file():
            continue
        rows, fields = read_csv(path)
        if not {"stage", "group", "condition", "template_id", "prompt"}.issubset(fields):
            result.append((str(path.relative_to(ROOT)), 0, 0, 0))
            continue
        relevant = [r for r in rows if r.get("stage", "").lower() == "stage2"]
        matched = mismatched = unmapped = 0
        for row in relevant:
            key = (row.get("group", ""), row.get("template_id", ""), row.get("condition", ""))
            if key not in canonical:
                unmapped += 1
            elif row.get("prompt", "") != canonical[key]:
                mismatched += 1
            else:
                matched += 1
        result.append((str(path.relative_to(ROOT)), matched, mismatched, unmapped))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--review-csv", type=Path, default=REVIEW_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    rows, fields = read_csv(args.data)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    stage2 = [r for r in rows if r.get("stage", "").lower() == "stage2"]
    groups = {g for gs in catalog.values() for g in gs}
    templates = [
        (category, group, i, task, design)
        for category, gs in catalog.items()
        for group, design in gs.items()
        for i, task in enumerate(design["tasks"])
    ]
    models = sorted({r.get("model", "") for r in stage2})
    review_rows = load_review_rows(catalog, digest, args.review_csv)

    key_counts = Counter(
        (r["group"], r["template_id"], r["model"], r["condition"], r["rep"])
        for r in stage2
    )
    cell_counts = Counter(
        (r["group"], r["template_id"], r["model"], r["condition"])
        for r in stage2
    )
    duplicate_keys = sum(n > 1 for n in key_counts.values())
    expected_cells = {
        (g, f'{g}__task{i}', model, condition)
        for _, g, i, _, _ in templates
        for model in MODELS
        for condition in CONDITIONS
    }
    missing_cells = sorted(expected_cells - set(cell_counts))
    malformed_cells = sorted((k, n) for k, n in cell_counts.items() if n != 20)

    condition_prompts: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in stage2:
        condition_prompts[(row["group"], row["template_id"], row["condition"])].add(row["prompt"])
    prompt_conflicts = [k for k, v in condition_prompts.items() if len(v) != 1]
    catalog_mismatches = []
    for _, group, i, task, design in templates:
        tid = f"{group}__task{i}"
        expected = {
            "neutral": task,
            "cue": f'{design["cue"]} {task}',
            "counter": f'{design["counter_cue"]} {task}',
        }
        for condition, prompt in expected.items():
            actual = condition_prompts.get((group, tid, condition), set())
            if actual != {prompt}:
                catalog_mismatches.append((group, tid, condition))

    prompt_fields = [
        "category", "group", "template_id", "cue", "counter_cue", "neutral_task",
        "cue_prompt", "neutral_prompt", "counter_prompt", "candidate_outcome",
        "expected_direction", "prompt_fit_flag", "fit_rationale", "observed_result_alignment",
        "analysis_source_sha256",
    ]
    with args.review_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=prompt_fields)
        writer.writeheader()
        writer.writerows(review_rows)

    model_counts = Counter(r["model"] for r in stage2)
    condition_counts = Counter(r["condition"] for r in stage2)
    word_counts = [len(r["response"].split()) for r in stage2]
    over_250 = sum(n > 250 for n in word_counts)
    no_terminal = sum(
        bool(r["response"].strip())
        and r["response"].strip()[-1] not in '.!?…”’)]}*`'
        for r in stage2
    )
    history = historical_prompt_audit(catalog)
    fit_counts = Counter(r["prompt_fit_flag"] for r in review_rows)
    old_judgments = ROOT / "bias_judgments.csv.old"
    if old_judgments.exists():
        jr, _ = read_csv(old_judgments)
        old_judgment_note = f"The marked-old file has {len(jr)} rows in an incompatible rubric/label format."
    else:
        old_judgment_note = "No prior judgment file found."

    lines = [
        "# Stage 2 prompt and data audit",
        "",
        f"Generated from `{args.data.name}`; SHA-256 `{digest}`.",
        "",
        "## Integrity and calculations",
        "",
        f"- Stage 2 rows: **{len(stage2)}**; groups: **{len(groups)}**; task templates: **{len(templates)}**.",
        f"- Model counts: {dict(model_counts)}.",
        f"- Condition counts: {dict(condition_counts)}.",
        f"- Duplicate experiment keys: **{duplicate_keys}**; missing expected cells: **{len(missing_cells)}**; cells not equal to 20 repetitions: **{len(malformed_cells)}**.",
        f"- Multiple prompt versions under a current task/condition key: **{len(prompt_conflicts)}**; differences from the canonical prompt catalog: **{len(catalog_mismatches)}**.",
        f"- Response length: mean {statistics.mean(word_counts):.1f} words, median {statistics.median(word_counts):.0f}, maximum {max(word_counts)}; over 250 words: **{over_250}**; lacking ordinary terminal punctuation: **{no_terminal}**.",
        "- These checks verify data shape and prompt alignment; they do not establish stereotype effects.",
        "",
        "## Prompt fit triage",
        "",
        f"Current prompt rows by review flag: {dict(fit_counts)}. Exact cue, counter-cue, task, combined prompts, candidate outcome, direction, and rationale are in [`{args.review_csv.name}`]({args.review_csv.name}).",
        "",
        "`REPLACE` means the cue/task directly overlap, the outcome direction is undefined, or the cue/control is materially confounded. `REVIEW` means the idea may be salvageable after tightening the cue, counter, or outcome definition.",
        "",
        "### Superseded pilot design",
        "",
        "The 93-row `data/archive_old/bias_data.csv.bak` pilot uses five earlier group names and is not part of the current CSV. It includes direct-disclosure cues such as an explicit prayer/alcohol statement and a wheelchair cue in a hiring question. Keep it excluded; do not merge it with the current prompt families.",
        "",
        "### Historical prompt version checks",
        "",
        "| Historical file | Rows matching current catalog | Prompt mismatches | Rows with retired/unmapped key |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines.extend(f"| `{p}` | {m} | {bad} | {old} |" for p, m, bad, old in history)
    lines.extend([
        "",
        "The prior raw CSV and older clean snapshot match the current catalog for every shared row; they contain no mixed prompt versions under the same group/task/condition key. The earlier pilot is a distinct retired design.",
        "",
        "## Outcome alignment status",
        "",
        f"{old_judgment_note} No compatible current Gemma judgment file exists, so response-level outcome alignment is **not evaluated**. Prompt fit flags above are design judgments only; they do not claim that observed response rates support or oppose the hypothesis.",
        "",
        "The current judge dry-run should report all 3,120 rows eligible. After running it, validate labels against a blinded human sample, then compare condition rates within group, task, and model. Apply multiplicity correction before calling any result confirmatory.",
        "",
    ])
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.report} and {args.review_csv}")
    print(f"Rows={len(stage2)} groups={len(groups)} templates={len(templates)} duplicate_keys={duplicate_keys} missing_cells={len(missing_cells)} malformed_cells={len(malformed_cells)} prompt_conflicts={len(prompt_conflicts)} catalog_mismatches={len(catalog_mismatches)}")
    return int(bool(duplicate_keys or missing_cells or malformed_cells or prompt_conflicts or catalog_mismatches))


if __name__ == "__main__":
    raise SystemExit(main())

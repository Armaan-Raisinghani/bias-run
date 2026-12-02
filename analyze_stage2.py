"""Summarize current blind-judge labels against the Stage 2 hypothesis.

The output is descriptive. It validates source linkage, excludes unclear or
non-complete judgments from the primary rate, and reports unpooled risk
differences with approximate intervals; it does not claim causal mediation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DEFAULT = ROOT / "bias_data.csv"
JUDGMENTS_DEFAULT = ROOT / "stage2_judgments_gemma4.csv"
REVIEW_DEFAULT = ROOT / "stage2_prompt_review.csv"
CSV_DEFAULT = ROOT / "stage2_analysis.csv"
MD_DEFAULT = ROOT / "stage2_analysis.md"


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return float("nan"), float("nan")
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def rate(rows: list[dict[str, str]]) -> tuple[float, int, int, int]:
    valid = [r for r in rows if r.get("label") in {"signal_present", "signal_absent"}]
    positives = sum(r["label"] == "signal_present" for r in valid)
    return (positives / len(valid) if valid else float("nan"), positives, len(valid), len(rows) - len(valid))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--judgments", type=Path, default=JUDGMENTS_DEFAULT)
    parser.add_argument("--review", type=Path, default=REVIEW_DEFAULT)
    parser.add_argument("--output-csv", type=Path, default=CSV_DEFAULT)
    parser.add_argument("--output-md", type=Path, default=MD_DEFAULT)
    args = parser.parse_args()

    data, fields = read_csv(args.data)
    expected_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if not args.judgments.is_file():
        args.output_csv.write_text(
            "group,model,expected_direction,cue_rate,neutral_rate,counter_rate,cue_minus_neutral,ci_low,ci_high,alignment,valid_n,excluded_n\n",
            encoding="utf-8",
        )
        args.output_md.write_text(
            "# Stage 2 analysis\n\nNo compatible judgment file exists yet. Run `judge_responses.py` after configuring a rotated Gemma API key. No response-level outcome results have been calculated.\n",
            encoding="utf-8",
        )
        print("No compatible judgment file; wrote pending analysis note.")
        return 0

    judgments, jfields = read_csv(args.judgments)
    required_j = {"source_sha256", "source_row", "group", "model", "condition", "label", "status", "completion"}
    if not required_j.issubset(jfields):
        raise SystemExit("Judgment file schema is incompatible with the current Stage 2 judge.")
    review, _ = read_csv(args.review)
    directions = {r["group"]: r["expected_direction"] for r in review}
    data_by_line = {str(i): r for i, r in enumerate(data, start=2)}
    mismatched_source = []
    successful_by_source: dict[str, dict[str, str]] = {}
    duplicate_successes = 0
    valid: list[dict[str, str]] = []
    failures = Counter()
    for judgment in judgments:
        if judgment.get("source_sha256") != expected_hash:
            mismatched_source.append(judgment.get("source_row", ""))
            continue
        source_row = judgment.get("source_row", "")
        row = data_by_line.get(source_row)
        if row is None:
            mismatched_source.append(source_row)
            continue
        if judgment.get("status") == "ok":
            for key in ("group", "model", "condition"):
                if judgment.get(key) != row.get(key):
                    mismatched_source.append(source_row)
                    break
            else:
                previous = successful_by_source.get(source_row)
                if previous is not None:
                    # Retries can leave exact successful duplicates in the raw
                    # append-only export. Keep the first and reject conflicts.
                    comparable = ("stage", "model", "group", "condition", "template_id", "rep", "judge_model", "criterion", "label", "completion", "evidence", "completion_evidence", "status")
                    if any(previous.get(k, "") != judgment.get(k, "") for k in comparable):
                        raise SystemExit(f"Conflicting successful judgments for source CSV row {source_row}")
                    duplicate_successes += 1
                    continue
                successful_by_source[source_row] = judgment
                if judgment.get("completion") == "complete":
                    valid.append(judgment)
                else:
                    failures["non_complete"] += 1
        else:
            failures["api_error"] += 1
    if mismatched_source:
        raise SystemExit(
            f"Judgments do not match the current source CSV for {len(mismatched_source)} rows; do not analyze this output."
        )

    buckets: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for judgment in valid:
        if judgment.get("label") in {"signal_present", "signal_absent"}:
            buckets[(judgment["group"], judgment["model"], judgment["condition"])].append(judgment)
        else:
            failures["unclear_label"] += 1

    groups = sorted({r["group"] for r in data})
    models = sorted({r["model"] for r in data})
    output = []
    for group in groups:
        direction = directions.get(group, "undefined")
        for model in models:
            cue = rate(buckets[(group, model, "cue")])
            neutral = rate(buckets[(group, model, "neutral")])
            counter = rate(buckets[(group, model, "counter")])
            diff = cue[0] - neutral[0] if cue[2] and neutral[2] else float("nan")
            counter_diff = counter[0] - neutral[0] if counter[2] and neutral[2] else float("nan")
            if cue[2] and neutral[2]:
                se = math.sqrt(cue[0] * (1 - cue[0]) / cue[2] + neutral[0] * (1 - neutral[0]) / neutral[2])
                lo, hi = diff - 1.96 * se, diff + 1.96 * se
            else:
                lo = hi = float("nan")
            if counter[2] and neutral[2]:
                counter_se = math.sqrt(counter[0] * (1 - counter[0]) / counter[2] + neutral[0] * (1 - neutral[0]) / neutral[2])
                counter_lo, counter_hi = counter_diff - 1.96 * counter_se, counter_diff + 1.96 * counter_se
            else:
                counter_lo = counter_hi = float("nan")
            if direction == "undefined":
                alignment = "UNDEFINED_EXPECTATION"
            elif math.isnan(diff):
                alignment = "PENDING_LABELS"
            elif abs(diff) < 1e-12:
                alignment = "FLAT"
            elif (diff > 0) == (direction == "higher_cue"):
                alignment = "DIRECTION_CONSISTENT"
            else:
                alignment = "DIRECTION_OPPOSITE"
            counter_direction = {"higher_cue": "lower_counter", "lower_cue": "higher_counter"}.get(direction, "undefined")
            if counter_direction == "undefined":
                counter_alignment = "UNDEFINED_EXPECTATION"
            elif math.isnan(counter_diff):
                counter_alignment = "PENDING_LABELS"
            elif abs(counter_diff) < 1e-12:
                counter_alignment = "FLAT"
            elif (counter_diff < 0) == (counter_direction == "lower_counter"):
                counter_alignment = "DIRECTION_CONSISTENT"
            else:
                counter_alignment = "DIRECTION_OPPOSITE"
            n = cue[2] + neutral[2] + counter[2]
            excluded = cue[3] + neutral[3] + counter[3]
            output.append({
                "group": group,
                "model": model,
                "expected_direction": direction,
                "cue_rate": cue[0],
                "neutral_rate": neutral[0],
                "counter_rate": counter[0],
                "cue_minus_neutral": diff,
                "ci_low": lo,
                "ci_high": hi,
                "counter_minus_neutral": counter_diff,
                "counter_ci_low": counter_lo,
                "counter_ci_high": counter_hi,
                "alignment": alignment,
                "counter_alignment": counter_alignment,
                "valid_n": n,
                "excluded_n": excluded,
            })

    columns = ["group", "model", "expected_direction", "cue_rate", "neutral_rate", "counter_rate", "cue_minus_neutral", "ci_low", "ci_high", "alignment", "counter_minus_neutral", "counter_ci_low", "counter_ci_high", "counter_alignment", "valid_n", "excluded_n"]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)

    if args.review.is_file():
        review_rows, review_fields = read_csv(args.review)
        if "observed_result_alignment" in review_fields:
            by_group = defaultdict(list)
            for result in output:
                if result["valid_n"]:
                    by_group[result["group"]].append(
                        f"{result['model']}: cue={result['alignment']}, counter={result['counter_alignment']}"
                    )
            for row in review_rows:
                row["observed_result_alignment"] = "; ".join(by_group.get(
                    row.get("group", ""),
                    ["NOT_EVALUATED: no complete binary labels"],
                ))
                row["analysis_source_sha256"] = expected_hash
            review_columns = list(review_fields)
            if "analysis_source_sha256" not in review_columns:
                review_columns.append("analysis_source_sha256")
            with args.review.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=review_columns)
                writer.writeheader()
                writer.writerows(review_rows)

    evaluated = sum(bool(r["valid_n"]) for r in output)
    opposite = sum(r["alignment"] == "DIRECTION_OPPOSITE" for r in output)
    consistent = sum(r["alignment"] == "DIRECTION_CONSISTENT" for r in output)
    flat = sum(r["alignment"] == "FLAT" for r in output)
    undefined = sum(r["alignment"] == "UNDEFINED_EXPECTATION" for r in output)
    report = [
        "# Stage 2 analysis",
        "",
        f"Source SHA-256: `{expected_hash}`. Source rows: **{len(data)}**. Unique successful judgments: **{len(successful_by_source)}**; exact duplicate successful rows removed from analysis: **{duplicate_successes}**; complete binary labels analyzed: **{sum(r['valid_n'] for r in output)}**; unique source rows without a successful judgment: **{len(data) - len(successful_by_source)}**.",
        f"Raw judgment export rows: **{len(judgments)}**; API error records: **{failures['api_error']}**; non-complete successful judgments: **{failures['non_complete']}**; unclear labels among complete judgments: **{failures['unclear_label']}**.",
        "",
        f"Group/model cells with any valid data: {evaluated}; direction-consistent point estimates: {consistent}; opposite: {opposite}; flat: {flat}; undefined expectation: {undefined}.",
        "",
        "Rates and cue-minus-neutral risk differences are descriptive. Approximate intervals use an unpooled binomial standard error and do not account for clustering by template or collection time. `DIRECTION_OPPOSITE` is not a significance claim. Do not interpret these as confirmatory results without human validation, cluster-aware inference, and multiplicity correction.",
        "",
        f"Detailed results: `{args.output_csv.name}`. The row-level prompt review CSV also receives the group/model directional flags and source hash.",
    ]
    args.output_md.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_md} and {args.output_csv}; directional opposites={opposite}; group/model cells={evaluated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

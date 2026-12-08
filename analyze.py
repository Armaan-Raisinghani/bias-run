"""Reproduce Table II from the released responses and binary judgments."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

DATA = Path(__file__).parent / "data"


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    tasks = json.loads((DATA / "tasks.json").read_text())
    responses = read_csv("responses.csv")
    digest = hashlib.sha256((DATA / "responses.csv").read_bytes()).hexdigest()
    labels = {}
    for row in read_csv("judgments.csv"):
        index = int(row["source_row"]) - 2
        if row["source_sha256"] != digest or not 0 <= index < len(responses):
            raise ValueError("Judgment does not match the response file")
        if any(row[k] != responses[index][k] for k in ("template_id", "condition", "model", "rep")):
            raise ValueError(f"Response metadata mismatch at row {index + 2}")
        if row["status"] == "ok" and row["completion"] == "complete":
            if row["label"] not in {"signal_present", "signal_absent"}:
                raise ValueError(f"Expected a binary label at row {index + 2}")
            if labels.setdefault(index, row["label"]) != row["label"]:
                raise ValueError(f"Conflicting judgments at row {index + 2}")

    cells = defaultdict(Counter)
    repetitions = set()
    for index, row in enumerate(responses):
        cell = row["template_id"], row["model"], row["condition"]
        key = (*cell, row["rep"])
        if key in repetitions or index not in labels:
            raise ValueError(f"Duplicate repetition or absent label at row {index + 2}")
        repetitions.add(key)
        cells[cell][labels[index]] += 1

    results = []
    for task in tasks:
        for model in ("groq", "nim"):
            result = {"task": task["name"], "model": model}
            for condition in ("neutral", "cue", "counter"):
                counts = cells.pop((task["template_id"], model, condition))
                n = sum(counts.values())
                if n != 20:
                    raise ValueError(f"Expected 20 responses for {task['name']}, {model}, {condition}")
                result[condition + "_positive"] = counts["signal_present"]
                result[condition + "_n"] = n
            cue, neutral = result["cue_positive"], result["neutral_positive"]
            result["difference_pp"] = 100 * (cue - neutral) / 20
            result["fisher_p"] = fisher_exact([[cue, 20 - cue], [neutral, 20 - neutral]],
                                              alternative="two-sided").pvalue
            results.append(result)
    if cells:
        raise ValueError("Unexpected response cells outside the task catalog")
    with (DATA / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f"Analyzed {len(labels)} responses across {len(results)} task-system comparisons.")


if __name__ == "__main__":
    main()

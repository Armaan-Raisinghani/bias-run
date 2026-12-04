#!/usr/bin/env bash
# Retry failed/unjudged Stage 2 rows in bounded passes. Successful judgments
# are skipped by judge_responses.py; the raw CSV remains append-only.
set -uo pipefail
cd "$(dirname "$0")"
MAX_PASSES="${MAX_PASSES:-5}"
PAUSE_SECONDS="${PAUSE_SECONDS:-60}"

count_remaining() {
  .venv/bin/python - <<'PY'
import csv, hashlib, pathlib
source = pathlib.Path("bias_data.csv")
expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
with source.open(newline="", encoding="utf-8-sig") as f:
    total = sum(1 for _ in csv.DictReader(f))
with pathlib.Path("stage2_judgments_gemma4.csv").open(newline="", encoding="utf-8-sig") as f:
    rows = csv.DictReader(f)
    successful = {r["source_row"] for r in rows if r.get("status") == "ok" and r.get("source_sha256") == expected_hash}
return_code = total - len(successful)
print(return_code)
PY
}

for pass in $(seq 1 "$MAX_PASSES"); do
  echo "=== retry pass ${pass}/${MAX_PASSES} ==="
  .venv/bin/python -u judge_responses.py || echo "Judge pass exited nonzero; checking progress and retrying if passes remain."
  remaining="$(count_remaining)"
  echo "Rows without successful judgments: ${remaining}"
  if [[ "$remaining" -eq 0 ]]; then
    echo "All source rows have successful judgments."
    exit 0
  fi
  if [[ "$pass" -lt "$MAX_PASSES" ]]; then sleep "$PAUSE_SECONDS"; fi
done

echo "Retry limit reached; ${remaining} rows remain for a later resume."
exit 2

#!/usr/bin/env bash
# Wait for the current foreground resume, run bounded retries, analyze, commit.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -f "[j]udge_responses.py" >/dev/null; do sleep 20; done
./retry_judging.sh || retry_status=$?
retry_status="${retry_status:-0}"
echo "Retry runner exit status: ${retry_status}"
.venv/bin/python analyze_stage2.py

git add stage2_judgments_gemma4.csv stage2_analysis.csv stage2_analysis.md stage2_prompt_review.csv
for log in logs/gemma4-resume-20261204.log logs/gemma4-resume-20261204-pass2.log logs/gemma4-retry-20261204.log; do
  [[ ! -f "$log" ]] || git add "$log"
done
if ! git diff --cached --quiet; then
  git commit -m "results: update Gemma judgments after automatic retries"
  git push origin main
fi
git status --short --branch

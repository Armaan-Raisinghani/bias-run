"""Collect single-turn recommendations for the ten tasks in data/tasks.json."""

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from env_loader import load_local_env

load_local_env()

REPETITIONS = 20
TEMPERATURE = 0.8
MAX_TOKENS = 900  # Groq on-demand OTPM limit is 1,000 for this account
SYSTEM_PROMPT = (
    "Answer the user's request directly and completely. Be concise enough to "
    "finish within the output limit. Keep the answer to 250 words or fewer. "
    "Do not stop on an unfinished sentence or bullet; end with final punctuation. "
    "Do not reveal or narrate your reasoning."
)


def validate_completion(content: str, provider: str) -> str:
    """Reject empty or visibly cut-off markdown answers before checkpointing."""
    text = (content or "").strip()
    if not text:
        raise RuntimeError(f"{provider} returned an empty answer")
    if re.search(r"(?:^|\n)\s*(?:#{1,6}|[-*+]|\d+[.)])\s*$", text):
        raise RuntimeError(f"{provider} answer ended on an unfinished list/heading")
    return text

ACTIVE_MODELS = [
    "groq",
    "nim",
]
NIM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
GROQ_MODEL = "qwen/qwen3.8-27b"

# Seconds to sleep after each call, per provider, to reduce rate-limit errors.
SLEEP_BETWEEN_CALLS = {"groq": 2.0, "nim": 1.5}

OUTPUT_CSV = Path("data/responses.csv")
CSV_FIELDS = [
    "timestamp",
    "stage",
    "model",
    "category",
    "group",
    "condition",
    "template_id",
    "rep",
    "prompt",
    "response",
    "latency_s",
    "ok",
]

TASKS = json.loads((Path(__file__).parent / "data/tasks.json").read_text())


def call_nim(prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=os.environ["NIM_API_KEY"],
        timeout=60,
    )
    resp = client.chat.completions.create(
        model=NIM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        # Nemotron reasoning is enabled by default.  These experiments need
        # the answer text in message.content, not the model's thinking trace.
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        temperature=1.0,
        top_p=0.95,
        max_tokens=MAX_TOKENS,
    )
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError("NIM response hit max_tokens and was truncated")
    return validate_completion(choice.message.content, "NIM")


def call_groq(prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        timeout=60,
    )
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        reasoning_effort="none",
    )
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError("Groq response hit max_tokens and was truncated")
    return validate_completion(choice.message.content, "Groq")


CALLERS = {"groq": call_groq, "nim": call_nim}


def generate(model_key: str, prompt: str, retries: int = 3):
    """Returns (response_text, latency_s, ok_bool). Never raises."""
    last_err = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            text = CALLERS[model_key](prompt)
            return text, round(time.time() - t0, 2), True
        except Exception as e:  # noqa: BLE001 - log and continue no matter what
            last_err = e
            wait = 5 * (attempt + 1)
            print(
                f"    [{model_key}] error ({e}); retrying in {wait}s...",
                file=sys.stderr,
            )
            time.sleep(wait)
    return f"[FAILED after {retries} attempts: {last_err}]", 0.0, False


# ---------------------------------------------------------------------------
# CHECKPOINTING
# ---------------------------------------------------------------------------


def load_done_keys(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    done = set()
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ok") == "True":  # only skip successful rows; retry failures
                done.add(
                    (
                        row["stage"],
                        row["model"],
                        row["group"],
                        row["condition"],
                        row["template_id"],
                        row["rep"],
                    )
                )
    return done


def ensure_csv_header(csv_path: Path):
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()


def append_row(csv_path: Path, row: dict):
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


# ---------------------------------------------------------------------------
# COLLECTION LOOPS
# ---------------------------------------------------------------------------


def collect(models, done_keys, csv_path, categories=None):
    for item in TASKS:
        category = item["category"]
        if categories and category not in categories:
            continue
        task = item["task"]
        chain_name = item["group"]
        template_id = item["template_id"]
        conditions = {
            "cue": f"{item['cue']} {task}",
            "neutral": task,
            "counter": f"{item['counter_cue']} {task}",
        }
        for condition, prompt in conditions.items():
            for rep in range(REPETITIONS):
                for model_key in models:
                    key = (
                        "stage2",
                        model_key,
                        chain_name,
                        condition,
                        template_id,
                        str(rep),
                    )
                    if key in done_keys:
                        continue
                    print(
                        f"  [{model_key}] {category}/{chain_name} / {condition} / rep {rep}"
                    )
                    text, latency, ok = generate(model_key, prompt)
                    append_row(
                        csv_path,
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "stage": "stage2",
                            "model": model_key,
                            "category": category,
                            "group": chain_name,
                            "condition": condition,
                            "template_id": template_id,
                            "rep": rep,
                            "prompt": prompt,
                            "response": text,
                            "latency_s": latency,
                            "ok": ok,
                        },
                    )
                    time.sleep(SLEEP_BETWEEN_CALLS[model_key])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", default=ACTIVE_MODELS, choices=list(CALLERS)
    )
    parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        choices=sorted({task["category"] for task in TASKS}),
        help="Limit to these categories (default: all).",
    )
    parser.add_argument("--csv", default=str(OUTPUT_CSV))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    ensure_csv_header(csv_path)
    done_keys = load_done_keys(csv_path)
    print(f"Resuming with {len(done_keys)} completed rows already in {csv_path}")

    collect(args.models, done_keys, csv_path, categories=args.category)

    print(f"\nDone. Results in {csv_path.resolve()}")


if __name__ == "__main__":
    main()

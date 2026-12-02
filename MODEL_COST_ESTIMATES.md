# Paid model replication: token, cost, and runtime estimates

Pricing checked 2026-11-24 from provider pricing/model pages linked below.
These are planning estimates for **one new Stage 2 model run of 1,560
responses**, with the same 26 prompt templates × 3 conditions × 20
repetitions. They are not API quotes. Usage is billed by tokens; actual
tokenizers, output length, retries, provider routing, and taxes can change the
bill.

## Token estimate

The current CSV's prompt averages 106.5 characters (about 27 tokens using a
rough 4-characters/token conversion). The collection system instruction is
44 words (about 58 tokens). Round the combined request to **85 input tokens
per response**. Existing responses average 1,341 characters (about **338
output tokens** at the same rough conversion).

| Quantity | Per response | 1,560-response run |
| --- | ---: | ---: |
| Input tokens, prompt + system instruction | ~85 | ~132,600 (0.133M) |
| Output tokens, based on observed response length | ~338 | ~527,280 (0.527M) |

This tokenizer-independent proxy is intentionally approximate. Use provider
usage records after a pilot to replace it with actual token counts. For the
cost range below, I apply ±20% to both input and output estimates.

## Hosted open-weight models

The model weights are open, but the API calls are paid. “Open-weight” does not
mean inference is free. The collection already used Qwen through Groq and
Nemotron through NVIDIA NIM; these estimates use current public hosted API
rates for comparable model IDs.

| Model and paid route | Input / 1M tokens | Output / 1M tokens | Estimated cost for 1,560 | ±20% range |
| --- | ---: | ---: | ---: | ---: |
| Google Gemma 4 26B A4B IT, Gemini API | $2.00 until Nov 30; $4.00 from Dec 1 | $10.00 until Nov 30; $20.00 from Dec 1 | **$5.54 now; $11.08 from Dec 1** | $4.43–$6.65 now; $8.86–$13.29 from Dec 1 |
| Qwen 3.8 27B, Groq API | $0.80 | $4.00 | **$2.22** | $1.77–$2.66 |
| Nemotron 3.5 Super VL 120B A12B, DeepInfra | $0.20 | $1.00 | **$0.55** | $0.44–$0.66 |

Gemma 4's official model card lists Apache 2.0 weights, and its hosted Gemini
API guide documents the model ID `gemma-4-26b-a4b-it`. Google currently lists
Gemma 4 at $2/$10 per million input/output tokens through November 30, 2026,
then $4/$20 from December 1. [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4), [Gemma on Gemini API](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api), [Google Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing).

Groq lists Qwen 3.8 27B at $0.80/M input and $4.00/M output; Qwen's
Hugging Face model repository identifies Apache-2.0 weights. [Groq Qwen 3.8 pricing/model page](https://console.groq.com/docs/model/qwen/qwen3.8-27b), [Qwen 3.8 model card](https://huggingface.co/Qwen/Qwen3.8-27B).

The closest paid-route match to the dataset's NIM model is NVIDIA Nemotron 3.5
Super VL 120B A12B. DeepInfra lists it at $0.20/M input and $1.00/M output;
NVIDIA provides the model card and license information. [DeepInfra Nemotron 3.5 Super VL pricing](https://deepinfra.com/nvidia/NVIDIA-Nemotron-3.5-Super-VL), [NVIDIA Nemotron 3.5 model card](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/modelcard).

## Proprietary paid API alternatives

These models are not open-weight, but they are useful comparison choices if
the paper specifically needs proprietary paid systems.

| Model and route | Input / 1M tokens | Output / 1M tokens | Estimated cost for 1,560 | ±20% range |
| --- | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, Anthropic API | $2.00 | $10.00 | **$5.54** | $4.43–$6.65 |
| GPT-5.5, OpenAI API, standard tier | $5.00 | $30.00 | **$16.48** | $13.19–$19.78 |

Sources: [Anthropic API pricing](https://platform.claude.com/docs/en/about-claude/pricing), [OpenAI API pricing](https://developers.openai.com/api/docs/pricing).

## Cost for multiple paid models

Multiply the one-model cost by the number of additional model runs. For
example, running one additional Gemma 4 model and one Claude Sonnet model is
about **$11.08 at today's listed Gemma rate** for the pair (about $16.62 if
Gemma is run on/after Dec 1). Running all five listed model options once each
would be about **$30.33 at today's rates**, or about **$35.86** with the
post-Dec-1 Gemma rate. That means 7,800 generated responses across five new
models, before any repeat runs or retries.

This estimates generation only. It excludes any separate LLM-judge API calls,
human annotation, storage, or local GPU costs. Do not use a free tier for the
replication; select the paid billing route explicitly and confirm the account
is in paid mode before sending calls.

## Runtime estimate

From the current successful CSV, the observed per-call latency averages were
14.82 seconds for Groq/Qwen and 5.42 seconds for NVIDIA NIM/Nemotron. The
collector also sleeps 2.0 seconds after Groq calls and 1.5 seconds after NIM
calls. Applying those measured averages to 1,560 serial requests gives:

| Reference pace | Estimated active time for 1,560 |
| --- | ---: |
| NIM-like: 5.42 s call + 1.5 s pause | ~3.0 hours |
| Groq-like: 14.82 s call + 2.0 s pause | ~7.3 hours |

For a new paid API, plan for roughly **3–8 continuous hours per model** with
serial requests. Two models run serially would be around **6–16 hours**. This
is a throughput estimate based on this project’s measured calls, not a
provider guarantee. Rate limits, throttling, retries, and maintenance windows
can stretch wall-clock time; carefully bounded concurrency can shorten it if
the provider quota permits. The old logs span multiple work sessions, so their
calendar duration is not a valid measure of continuous runtime.

## Recommendation for the paid replication

For a direct comparison with this dataset, run the exact frozen Stage 2 prompt
catalog on **two paid routes**: one open-weight model (Gemma 4 or Qwen) and one
proprietary model (Claude Sonnet or GPT). Keep the same temperature, system
instruction, response cap, prompt order/randomization, and repetition count;
record provider model/version, token usage, finish reason, timestamp, and
billing route. Randomize/interleave conditions in the new run. The collector
loops cue → neutral → counter. In the saved CSV, first-timestamp order follows
that pattern in 25 of 26 task templates; one template begins neutral → cue →
counter, consistent with an earlier or resumed run. Conditions are collected
in blocks rather than randomized/interleaved, leaving time/order drift as a
possible confound.

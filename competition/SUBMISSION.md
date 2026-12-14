# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507 (released as AceVikings/Escalate-4B)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @AceVikings
- Branch of the public fork that holds the final code: work

## What changed and why

Escalate-4B is Qwen3-4B-Instruct-2507 post-trained with Halo to know what it knows. For each task it reasons briefly, then ends with `{"answer", "confidence", "decision"}`, where the decision is to answer locally or to escalate to a stronger model; which model is left to the deployment. The base model states near-certain confidence whether or not it is right and almost never escalates.

The training data is program-generated math, code and logic tasks with program checkers. The base model answers each of 12,000 training-family tasks 8 times, and its own pass rate becomes the confidence target (below 0.5 means escalate). Halo SFT trains on the model's own reasoning followed by that calibrated JSON. Code, configs, generator, checkers and eval are in `competition/escalate/`.

## Result

Selective accuracy with 75% of items answered locally, on held-out template families: **0.7511 (base) → 0.8252 (Escalate-4B)**, mean of test splits A/B/C (0.7733 → 0.8489, 0.72 → 0.8222, 0.76 → 0.8044). Mean AURC goes from 0.2122 to 0.1539, mean ECE from 0.2622 to 0.1974, and mean local accuracy from 0.7133 to 0.7122.

Conditions: greedy decoding, max_new_tokens 1024, bf16 transformers in the Halo hopper-1.3.0 image on one H100. Seed *s* selects test split *s*. Invalid replies count as confident wrong answers. The full reports are in `competition/escalate/results/`.

## How to reproduce

```bash
python competition/escalate/eval.py --model AceVikings/Escalate-4B --seeds 0 1 2
python competition/escalate/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --seeds 0 1 2
```

One H100, about 15 minutes per model, no API keys. Training: `bash competition/escalate/pipeline.sh` (Modal, Halo hopper-1.3.0). Writeup: https://huggingface.co/spaces/AceVikings/Escalate-4B-writeup

## What it builds on

- Qwen/Qwen3-4B-Instruct-2507 (base model).
- Qwen/Qwen3-32B-FP8: its stored answers are the reference stronger model in the eval.

## Limits

- Measured only on verifiable math, code and logic tasks from held-out template families. Routing on open-ended chat is not measured.
- Confidence is calibrated to this task distribution.
- Ablations that were not released are reported in the manifest notes: distillation from Gemini Neon traces, and an offline-GRPO continuation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AceVikings, 2026-12-08

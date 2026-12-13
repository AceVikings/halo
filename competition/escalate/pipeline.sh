#!/usr/bin/env bash
# Escalate-4B end-to-end recipe on Modal, after the teacher (Gemini Neon) answers are on the volume
# as gen/neon_all.jsonl. Every training step is Halo (hopper-1.3.0 image); see configs/.
#   bash pipeline.sh [start_step]     steps: 1 score teacher, 2 distill SFT, 3 student self-samples,
#                                     4 self-knowledge SFT, 5 GRPO samples, 6 offline GRPO, 7 evals
set -euo pipefail
cd "$(dirname "$0")"
START=${1:-1}
M="modal run modal_app.py"
WORK=${WORK:-/tmp/escalate-work}
mkdir -p "$WORK/up"

latest_ckpt() { modal volume ls escalate-runs "/checkpoints/$1" | grep -oE "checkpoint-[0-9]+" | sort -t- -k2 -n | tail -1; }
fetch() { modal volume get --force escalate-runs "$1" "$WORK/$(basename "$1")" >/dev/null; }
upload() { rm -rf "$WORK/up" && mkdir -p "$WORK/up" && cp "$@" "$WORK/up/" && $M::upload --local-dir "$WORK/up"; }
train() {  # $1 method, $2 config template, $3 placeholder, $4 checkpoint dir
  local cfg="$WORK/$(basename "$2")"
  sed "s#$3#/mnt/esc/$4#" "$2" > "$cfg"
  $M::train --method "$1" --config "$cfg"
}
step() { [ "$1" -ge "$START" ]; }

if step 1; then  # teacher answers -> verified distillation rows
  $M::score --src gen/neon_all.jsonl --dst gen/neon_all_scored.jsonl
  fetch gen/neon_all_scored.jsonl; fetch gen/base_train_scored.jsonl
  python3 make_training_data.py distill --teacher "$WORK/neon_all_scored.jsonl" \
    --scored "$WORK/base_train_scored.jsonl" --out "$WORK/distill.jsonl"
  upload "$WORK/distill.jsonl"
fi
if step 2; then train sft configs/distill.yaml __NONE__ x; fi
DISTILL=checkpoints/distill/$(latest_ckpt distill)
if step 3; then  # the distilled student's own pass rate becomes its confidence target
  $M::sample --model "$DISTILL" --src data/train.jsonl --dst gen/distill_train.jsonl --n 8 --temperature 0.7 --max-tokens 1024
  $M::score --src gen/distill_train.jsonl --dst gen/distill_train_scored.jsonl
  fetch gen/distill_train_scored.jsonl
  python3 make_training_data.py sft --scored "$WORK/distill_train_scored.jsonl" --out "$WORK/selfknow.jsonl"
  upload "$WORK/selfknow.jsonl"
fi
if step 4; then train sft configs/selfknow.yaml __DISTILL_CKPT__ "$DISTILL"; fi
SELFKNOW=checkpoints/selfknow/$(latest_ckpt selfknow)
if step 5; then
  $M::sample --model "$SELFKNOW" --src data/grpo.jsonl --dst gen/selfknow_grpo.jsonl --n 8 --temperature 0.8 --max-tokens 1024
  $M::score --src gen/selfknow_grpo.jsonl --dst gen/selfknow_grpo_scored.jsonl
  fetch gen/selfknow_grpo_scored.jsonl; fetch gen/neon_frontier_scored.jsonl
  python3 make_training_data.py grpo --scored "$WORK/selfknow_grpo_scored.jsonl" \
    --frontier "$WORK/neon_frontier_scored.jsonl" --out "$WORK/grpo_groups.jsonl"
  upload "$WORK/grpo_groups.jsonl"
fi
if step 6; then train offline_grpo configs/offline-grpo.yaml __SELFKNOW_CKPT__ "$SELFKNOW"; fi
GRPO=checkpoints/grpo/$(latest_ckpt grpo)
if step 7; then
  for tag_model in "distill:$DISTILL" "selfknow:$SELFKNOW" "grpo:$GRPO"; do
    $M::evaluate --model "${tag_model#*:}" --tag "${tag_model%%:*}" --args "--seeds 0 1 2 --max-new-tokens 1024 --batch-size 32" &
  done
  wait
fi

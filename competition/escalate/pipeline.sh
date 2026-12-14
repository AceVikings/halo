#!/usr/bin/env bash
# Escalate-4B recipe on Modal. All training is Halo (hopper-1.3.0 image); configs/*-v3.yaml.
#   1 base model samples itself 8x on 12k train-family items, checked by the program checkers
#   2 self-knowledge SFT set: own reasoning + {answer, confidence = own pass rate, decision}
#   3 self-knowledge SFT (Halo)
#   4 SFT model samples 8x on grpo prompts -> reward groups (reward.py)
#   5 offline GRPO (Halo)
#   6 evals
#   bash pipeline.sh [start_step]
set -euo pipefail
cd "$(dirname "$0")"
START=${1:-1}
M="modal run modal_app.py"
BASE=Qwen/Qwen3-4B-Instruct-2507
WORK=${WORK:-/tmp/escalate-work-v3}
mkdir -p "$WORK"

latest_ckpt() { modal volume ls escalate-runs "/checkpoints/$1" | grep -oE "checkpoint-[0-9]+" | sort -t- -k2 -n | tail -1; }
fetch() { modal volume get --force escalate-runs "$1" "$WORK/$(basename "$1")" >/dev/null; }
upload_to() { local prefix=$1; shift; rm -rf "$WORK/up" && mkdir -p "$WORK/up" && cp "$@" "$WORK/up/" && $M::upload --local-dir "$WORK/up" --prefix "$prefix"; }
train() {  # $1 method, $2 config, $3 placeholder, $4 checkpoint dir
  local cfg="$WORK/$(basename "$2")"
  sed "s#$3#/mnt/esc/$4#" "$2" > "$cfg"
  $M::train --method "$1" --config "$cfg"
}
step() { [ "$1" -ge "$START" ]; }

if step 1; then
  python3 build_splits.py --out "$WORK/data" > /dev/null
  head -6000 "$WORK/data/distill.jsonl" > "$WORK/extra_6k.jsonl"
  upload_to data "$WORK/data/train.jsonl" "$WORK/data/grpo.jsonl" "$WORK/extra_6k.jsonl"
  $M::sample --model "$BASE" --src data/train.jsonl --dst gen/v3_base_train.jsonl --n 8 --temperature 0.7 --max-tokens 1024 &
  $M::sample --model "$BASE" --src data/extra_6k.jsonl --dst gen/v3_base_extra.jsonl --n 8 --temperature 0.7 --max-tokens 1024 &
  wait
  $M::score --src gen/v3_base_train.jsonl --dst gen/v3_base_train_scored.jsonl &
  $M::score --src gen/v3_base_extra.jsonl --dst gen/v3_base_extra_scored.jsonl &
  wait
fi
if step 2; then  # self-knowledge targets: own reasoning + JSON with the measured pass rate as confidence
  fetch gen/v3_base_train_scored.jsonl; fetch gen/v3_base_extra_scored.jsonl
  cat "$WORK/v3_base_train_scored.jsonl" "$WORK/v3_base_extra_scored.jsonl" > "$WORK/student_scored.jsonl"
  python3 make_training_data.py sft --scored "$WORK/student_scored.jsonl" --out "$WORK/selfknow_v3.jsonl"
  upload_to data "$WORK/selfknow_v3.jsonl"
fi
if step 3; then train sft configs/selfknow-v3.yaml __NONE__ x; fi
SELFKNOW=checkpoints/selfknow_v3/$(latest_ckpt selfknow_v3)
if step 4; then
  $M::sample --model "$SELFKNOW" --src data/grpo.jsonl --dst gen/v3_grpo.jsonl --n 8 --temperature 0.8 --max-tokens 1024
  $M::score --src gen/v3_grpo.jsonl --dst gen/v3_grpo_scored.jsonl
  fetch gen/v3_grpo_scored.jsonl
  python3 make_training_data.py grpo --scored "$WORK/v3_grpo_scored.jsonl" --out "$WORK/grpo_groups_v3.jsonl"
  upload_to data "$WORK/grpo_groups_v3.jsonl"
fi
if step 5; then train offline_grpo configs/offline-grpo-v3.yaml __SELFKNOW_CKPT__ "$SELFKNOW"; fi
GRPO=checkpoints/grpo_v3/$(latest_ckpt grpo_v3)
if step 6; then
  $M::evaluate --model "$SELFKNOW" --tag selfknow_v3 --args "--seeds 0 1 2 --max-new-tokens 1024 --batch-size 32" &
  $M::evaluate --model "$GRPO" --tag grpo_v3 --args "--seeds 0 1 2 --max-new-tokens 1024 --batch-size 32" &
  wait
fi
echo "PIPELINE DONE"

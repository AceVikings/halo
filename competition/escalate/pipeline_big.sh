#!/usr/bin/env bash
# Escalate-4B, large run: distillation on ~99k verified Gemini Neon traces, then self-knowledge SFT with teacher
# self-checks, then offline GRPO. All training is Halo (hopper-1.3.0 image) on Modal; configs/*-big.yaml.
#   bash pipeline_big.sh [start_step]   (teacher calls need GEMINI_API_KEY; see teacher/)
#   1 teacher answers -> verified distillation set   5 self-knowledge SFT
#   2 distillation SFT                               6 student samples on grpo prompts -> reward groups
#   3 student samples itself 8x on 12k items         7 offline GRPO
#   4 teacher self-checks -> self-knowledge set      8 evals
set -euo pipefail
cd "$(dirname "$0")"
START=${1:-1}
M="modal run modal_app.py"
WORK=${WORK:-/tmp/escalate-work-big}
TEACHER_DIR=${TEACHER_DIR:-$PWD/teacher}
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

if step 1; then  # teacher answers for train + distill + distill2 (built by build_splits.py), scored by the checkers
  python3 build_splits.py --out "$WORK/data"
  cat "$WORK/data/train.jsonl" "$WORK/data/distill.jsonl" "$WORK/data/distill2.jsonl" > "$WORK/teacher_in.jsonl"
  (cd "$TEACHER_DIR" && THREADS=64 python3 -I batch.py "$WORK/teacher_in.jsonl" "$WORK/teacher_out.jsonl")
  python3 -c "import sys; L=open(sys.argv[1]).readlines(); [open(f'{sys.argv[2]}{k}.jsonl','w').writelines(L[k::3]) for k in range(3)]" \
    "$WORK/teacher_out.jsonl" "$WORK/teacher_part_"
  upload_to gen "$WORK"/teacher_part_[012].jsonl
  for k in 0 1 2; do $M::score --src gen/teacher_part_$k.jsonl --dst gen/teacher_part_${k}_scored.jsonl & done; wait
  for k in 0 1 2; do fetch gen/teacher_part_${k}_scored.jsonl; done
  cat "$WORK"/teacher_part_[012]_scored.jsonl > "$WORK/teacher_scored.jsonl"
  fetch gen/base_train_scored.jsonl
  python3 make_training_data.py distill --teacher "$WORK/teacher_scored.jsonl" \
    --scored "$WORK/base_train_scored.jsonl" --out "$WORK/distill_big.jsonl"
  upload_to data "$WORK/distill_big.jsonl"
fi
if step 2; then train sft configs/distill-big.yaml __NONE__ x; fi
DISTILL=checkpoints/distill_big/$(latest_ckpt distill_big)
if step 3; then  # 12k items: train + the first 6k of distill
  [ -f "$WORK/data/distill.jsonl" ] || python3 build_splits.py --out "$WORK/data"
  head -6000 "$WORK/data/distill.jsonl" > "$WORK/distill_6k.jsonl"; upload_to data "$WORK/distill_6k.jsonl"
  $M::sample --model "$DISTILL" --src data/train.jsonl --dst gen/big_student_train.jsonl --n 8 --temperature 0.7 --max-tokens 1024 &
  $M::sample --model "$DISTILL" --src data/distill_6k.jsonl --dst gen/big_student_extra.jsonl --n 8 --temperature 0.7 --max-tokens 1024 &
  wait
  $M::score --src gen/big_student_train.jsonl --dst gen/big_student_train_scored.jsonl &
  $M::score --src gen/big_student_extra.jsonl --dst gen/big_student_extra_scored.jsonl &
  wait
fi
if step 4; then
  fetch gen/big_student_train_scored.jsonl; fetch gen/big_student_extra_scored.jsonl
  cat "$WORK/big_student_train_scored.jsonl" "$WORK/big_student_extra_scored.jsonl" > "$WORK/student_scored.jsonl"
  (cd "$TEACHER_DIR" && THREADS=128 python3 -I critique.py "$WORK/student_scored.jsonl" "$WORK/critiques.jsonl")
  python3 make_training_data.py selfknow --scored "$WORK/student_scored.jsonl" \
    --critiques "$WORK/critiques.jsonl" --out "$WORK/selfknow_big.jsonl"
  upload_to data "$WORK/selfknow_big.jsonl"
fi
if step 5; then train sft configs/selfknow-big.yaml __DISTILL_CKPT__ "$DISTILL"; fi
SELFKNOW=checkpoints/selfknow_big/$(latest_ckpt selfknow_big)
if step 6; then
  $M::sample --model "$SELFKNOW" --src data/grpo.jsonl --dst gen/big_grpo.jsonl --n 8 --temperature 0.8 --max-tokens 1024
  $M::score --src gen/big_grpo.jsonl --dst gen/big_grpo_scored.jsonl
  fetch gen/big_grpo_scored.jsonl
  python3 make_training_data.py grpo --scored "$WORK/big_grpo_scored.jsonl" --out "$WORK/grpo_groups_big.jsonl"
  upload_to data "$WORK/grpo_groups_big.jsonl"
fi
if step 7; then train offline_grpo configs/offline-grpo-big.yaml __SELFKNOW_CKPT__ "$SELFKNOW"; fi
GRPO=checkpoints/grpo_big/$(latest_ckpt grpo_big)
if step 8; then
  for tag_model in "distill_big:$DISTILL" "selfknow_big:$SELFKNOW" "grpo_big:$GRPO"; do
    $M::evaluate --model "${tag_model#*:}" --tag "${tag_model%%:*}" --args "--seeds 0 1 2 --max-new-tokens 1024 --batch-size 32" &
  done
  wait
fi
echo "PIPELINE DONE"

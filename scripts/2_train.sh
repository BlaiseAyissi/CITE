#!/usr/bin/env bash
# Train the teacher, one-shot CITE (the baseline) and the pursuit. Steps whose output exists are skipped.
#   bash scripts/2_train.sh slake 42 /path/Lingshu-7B data/slake/Slake1.0
set -euo pipefail
DS=$1; SEED=$2; BACKBONE=$3; IMAGES=$4
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}
POOLS=runs/pools/$DS; OV=runs/pools/${DS}_ov
T=runs/models/vl-teacher_${DS}_s${SEED}; C=runs/models/vl-cite_${DS}_s${SEED}; R=runs/models/vl-pursuit_${DS}_s${SEED}
COMMON="--backbone $BACKBONE --image-root $IMAGES ${MEM_FRAC:+--memory-fraction $MEM_FRAC}"

# full-image teacher
[ -f "$T/teacher_topk.pt" ] || $PY -m scripts.train_vl --model teacher --pools "$POOLS" --seed "$SEED" $COMMON
[ -f "$T/cell_saliency.pt" ] || $PY -m scripts.teacher_saliency_vl --teacher "$T" --pools "$POOLS" $COMMON

# one-shot CITE
[ -f "$C/metrics.json" ] || $PY -m scripts.train_vl --model cite --teacher "$T" --pools "$POOLS" --seed "$SEED" $COMMON
[ -f "$C/deferral_scores_test.jsonl" ] || $PY -m scripts.deferral_scores_vl --cite "$C" --pools "$POOLS" $COMMON

# pursuit: reader, occlusion target, look policies (the method's and the attention ablation)
PURSUIT="--pools $OV --teacher $T --seed $SEED $COMMON"
[ -f "$R/history.json" ] || $PY -m scripts.train_pursuit reader $PURSUIT
for SPLIT in train val; do
  [ -f "$R/cell_occlusion_$SPLIT.pt" ] || $PY -m scripts.occlusion_target --run "$R" --pools "$OV" --split $SPLIT $COMMON
done
for TARGET in occlusion attention; do
  [ -f "$R/history_policy_$TARGET.json" ] || $PY -m scripts.train_pursuit policy --target $TARGET $PURSUIT
done

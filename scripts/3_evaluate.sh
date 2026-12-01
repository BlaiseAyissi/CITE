#!/usr/bin/env bash
# Roll out and score the pursuit (method, attention ablation, random looks) and one-shot CITE.
#   bash scripts/3_evaluate.sh slake 42 /path/Lingshu-7B data/slake/Slake1.0
set -euo pipefail
DS=$1; SEED=$2; BACKBONE=$3; IMAGES=$4
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-python}
POOLS=runs/pools/$DS; OV=runs/pools/${DS}_ov
T=runs/models/vl-teacher_${DS}_s${SEED}; C=runs/models/vl-cite_${DS}_s${SEED}; R=runs/models/vl-pursuit_${DS}_s${SEED}
COMMON="--backbone $BACKBONE --image-root $IMAGES ${MEM_FRAC:+--memory-fraction $MEM_FRAC}"
SLAKE=""; [ "$DS" = slake ] && SLAKE="--slake-root $IMAGES"

$PY -m scripts.evaluate --teacher "$T" --cite "$C" --pools "$POOLS" $SLAKE
[ -f "reports/faithfulness_vl_${DS}_s${SEED}.json" ] || \
  $PY -m scripts.faithfulness_vl --teacher "$T" --cite "$C" --pools "$POOLS" $COMMON

for POLICY in occlusion attention random; do
  [ -f "$R/rollouts_${POLICY}_train.jsonl" ] || \
    $PY -m scripts.rollout_pursuit --run "$R" --pools "$OV" --policy $POLICY $COMMON
  $PY -m scripts.evaluate_pursuit --run "$R" --pools "$OV" --teacher "$T" --cite "$C" --policy $POLICY $SLAKE
done
for POLICY in occlusion attention; do
  [ -f "reports/faithfulness_pursuit_${DS}_s${SEED}_${POLICY}.json" ] || \
    $PY -m scripts.faithfulness_pursuit --run "$R" --pools "$OV" --policy $POLICY $COMMON
done

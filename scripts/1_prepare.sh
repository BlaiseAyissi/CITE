#!/usr/bin/env bash
# Build the evidence pools and train the fact retrievers.
#   bash scripts/1_prepare.sh slake data/slake/Slake1.0
# SLAKE comes first: the retrievers train on its knowledge questions and its knowledge graph serves both datasets.
#   SLAKE_ROOT=data/slake/Slake1.0 bash scripts/1_prepare.sh vqarad data/vqarad_images
set -euo pipefail
DS=$1; IMAGES=$2
SLAKE_ROOT=${SLAKE_ROOT:-data/slake/Slake1.0}; [ "$DS" = slake ] && SLAKE_ROOT=$IMAGES
BUILD="--dataset $DS --slake-root $SLAKE_ROOT"; [ "$DS" = vqarad ] && BUILD="$BUILD --vqarad-images $IMAGES"
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PYTHON:-python}; ENC=${ENCODER:+--encoder $ENCODER}
POOLS=runs/pools/$DS; OV=runs/pools/${DS}_ov
R=runs/retriever/slake/retriever.npz; R_OV=runs/retriever/slake_ov/retriever.npz

[ -f "$POOLS/meta.json" ] || $PY -m scripts.build_pools $BUILD $ENC
[ -f "$R" ] || $PY -m scripts.train_concept_retriever --pools runs/pools/slake
$PY -m scripts.build_pools $BUILD $ENC --concept-retriever "$R"

[ -f "$OV/meta.json" ] || $PY -m scripts.build_overview_pools --pools "$POOLS" --image-root "$IMAGES" $ENC
[ -f "$R_OV" ] || $PY -m scripts.train_concept_retriever --pools runs/pools/slake_ov
$PY -m scripts.build_overview_pools --pools "$POOLS" --image-root "$IMAGES" $ENC --concept-retriever "$R_OV"

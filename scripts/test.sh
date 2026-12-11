#!/usr/bin/env bash
# Decode the Karpathy test split with a checkpoint, then score everything.
#   bash scripts/test.sh output/baseline_none_s42/checkpoint-29-66420 none
#   bash scripts/test.sh output/hybrid_gate_xattn_s42/checkpoint-29-66420 gate_xattn
set -euo pipefail
CKPT=${1:?checkpoint dir}
MODE=${2:-none}
OSCAR_ROOT=${OSCAR_ROOT:-Oscar}
DATA_DIR=${DATA_DIR:-$OSCAR_ROOT/datasets/coco_caption}
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)

python $OSCAR_ROOT/oscar/run_captioning.py \
  --do_test --do_eval --test_yaml test.yaml --data_dir "$DATA_DIR" \
  --num_beams 5 --max_gen_length 20 --per_gpu_eval_batch_size 64 \
  --fusion_mode "$MODE" --dino_h5 features/dinov2_vitb14_test.h5 \
  --eval_model_dir "$CKPT"

echo "Now score with:"
echo "  python scripts/evaluate.py --karpathy_json data/dataset_coco.json \\"
echo "     --pred <name>=$CKPT/pred.coco_caption.test.beam5.max20.odlabels.tsv"

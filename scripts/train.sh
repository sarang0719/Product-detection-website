#!/usr/bin/env bash
# Train baseline and hybrid with IDENTICAL settings through the same patched script.
#   bash scripts/train.sh baseline            # --fusion_mode none
#   bash scripts/train.sh hybrid gate_xattn   # or cls_add / gate for ablations
#   SEED=2 bash scripts/train.sh hybrid gate_xattn
set -euo pipefail

RUN=${1:?usage: train.sh <baseline|hybrid> [fusion_mode]}
case "$RUN" in
  baseline) MODE=none ;;
  hybrid) MODE=${2:-gate_xattn} ;;
  *) echo "Expected baseline or hybrid" >&2; exit 2 ;;
esac
SEED=${SEED:-42}

OSCAR_ROOT=${OSCAR_ROOT:-Oscar}
DATA_DIR=${DATA_DIR:-$OSCAR_ROOT/datasets/coco_caption}          # VinVL COCO features + tags
PRETRAINED=${PRETRAINED:-$OSCAR_ROOT/pretrained_models/image_captioning/pretrained_base}  # Oscar+ Base pre-trained (NOT the caption-finetuned one)
DINO="features/dinov2_vitb14_train.h5 features/dinov2_vitb14_val.h5"
OUT=output/${RUN}_${MODE}_s${SEED}

# Batch 256 total. On one GPU use per_gpu 64 + gradient_accumulation_steps 4.
export PYTHONPATH=${PYTHONPATH:-}:$(pwd)
OSCAR_ROOT="$OSCAR_ROOT" python -m scripts.run_oscar \
  --model_name_or_path "$PRETRAINED" \
  --data_dir "$DATA_DIR" \
  --do_train --do_lower_case --evaluate_during_training --add_od_labels \
  --learning_rate 3e-5 --per_gpu_train_batch_size 64 --gradient_accumulation_steps 4 \
  --num_train_epochs 30 --tie_weights --freeze_embedding \
  --label_smoothing 0.1 --drop_worst_ratio 0.2 --drop_worst_after 20000 \
  --max_img_seq_length 50 --max_seq_a_length 40 --max_seq_length 70 \
  --num_beams 5 --max_gen_length 20 \
  --save_steps 5000 --seed "$SEED" \
  --fusion_mode "$MODE" --dino_h5 $DINO \
  --output_dir "$OUT"

# Optional stage 2: CIDEr optimisation (SCST) from the best cross-entropy checkpoint.
#   add: --scst --learning_rate 2e-6 (2e-6 to 5e-6) --num_train_epochs 5 --model_name_or_path <best xe ckpt>

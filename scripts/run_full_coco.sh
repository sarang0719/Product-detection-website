#!/usr/bin/env bash
set -euo pipefail

export VINVL_COCO_ROOT=${VINVL_COCO_ROOT:-data/vinvl_coco_full}
export VINVL_COCO_OUTPUT=${VINVL_COCO_OUTPUT:-output/vinvl_coco_full}
export VINVL_COCO_RESULTS=${VINVL_COCO_RESULTS:-results/vinvl_coco_full}
export PYTORCH_ENABLE_MPS_FALLBACK=1

python -m scripts.train_coco_stream "$@"
python -m scripts.coco_images --full --download test
python -m scripts.coco_extract --split test --fp16-cache
for mode in none gate_xattn; do
  python -m scripts.coco_model --stage test --mode "$mode" --full
done
python -m scripts.report_vinvl_coco --full

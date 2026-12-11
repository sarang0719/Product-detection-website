"""VinVL region features for an uploaded image (only needed for the upload demo).

The test-set demo (/caption/example) works without this file, because VinVL features
for COCO are already in Oscar's TSV files.

For uploads you need Microsoft's detector: https://github.com/microsoft/scene_graph_benchmark
with the VinVL checkpoint `vinvl_vg_x152c4.pth` and its config
`sgg_configs/vgattr/vinvl_x152c4.yaml` (TEST.OUTPUT_FEATURE True).

Implement `detect()` below with that repo's AttrRCNN model. It must return:
    feats      torch.FloatTensor (N <= 50, 2054) = 2048 region feature + 6 box values
               [x1/w, y1/h, x2/w, y2/h, (x2-x1)/w, (y2-y1)/h]   (same as Oscar's TSVs)
    od_labels  str, space-separated class names of the kept boxes, e.g. "man dog frisbee"
"""
from __future__ import annotations

raise ImportError(
    "VinVL detector not set up. Install scene_graph_benchmark and implement detect() "
    "in demo/vinvl_detector.py (instructions at the top of the file)."
)


def detect(img):  # pragma: no cover - template
    raise NotImplementedError

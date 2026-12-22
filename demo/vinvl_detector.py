"""Optional AttrRCNN bridge for the VinVL/Oscar deployment."""
import json
import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _load():
    from maskrcnn_benchmark.config import cfg as defaults
    from maskrcnn_benchmark.data.transforms import build_transforms
    from maskrcnn_benchmark.utils.checkpoint import DetectronCheckpointer
    from scene_graph_benchmark.AttrRCNN import AttrRCNN
    from scene_graph_benchmark.config import sg_cfg

    cfg = defaults.clone()
    cfg.set_new_allowed(True)
    cfg.merge_from_other_cfg(sg_cfg)
    cfg.set_new_allowed(False)
    cfg.merge_from_file(os.environ['VINVL_CONFIG'])
    cfg.MODEL.WEIGHT = os.environ['VINVL_WEIGHTS']
    cfg.MODEL.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg.TEST.OUTPUT_FEATURE = True
    cfg.freeze()
    model = AttrRCNN(cfg).to(cfg.MODEL.DEVICE).eval()
    DetectronCheckpointer(cfg, model).load(cfg.MODEL.WEIGHT, use_latest=False)
    with open(os.environ['VINVL_LABELS']) as f:
        labels = {int(v): k for k, v in json.load(f)['label_to_idx'].items()}
    return model, build_transforms(cfg, is_train=False), labels, cfg.MODEL.DEVICE


def pack_regions(features, boxes, scores, classes, labels, size):
    if features.ndim != 2 or features.size(1) != 2048 or not len(features):
        raise ValueError('Expected nonempty VinVL regions of width 2048')
    keep = scores.argsort(descending=True)[:50]
    width, height = size
    xy = boxes[keep].float() / features.new_tensor([width, height, width, height])
    wh = xy[:, 2:] - xy[:, :2]
    tags = ' '.join(labels[i] for i in classes[keep].tolist())
    return torch.cat((features[keep].float(), xy, wh), dim=1), tags


@torch.no_grad()
def detect(img):
    model, transform, labels, device = _load()
    x, _ = transform(img.convert('RGB'), target=None)
    pred = model(x.to(device))[0].to('cpu').resize(img.size).convert('xyxy')
    return pack_regions(pred.get_field('box_features'), pred.bbox, pred.get_field('scores'),
                        pred.get_field('labels'), labels, img.size)

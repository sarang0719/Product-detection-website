"""DINOv2 features for a single uploaded image (same settings as scripts/extract_dinov2.py)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision import transforms

_MODEL = None
_TF = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


@torch.no_grad()
def dino_features(img, device="cpu", model_name="dinov2_vitb14", grid=8):
    global _MODEL
    if _MODEL is None:
        _MODEL = torch.hub.load("facebookresearch/dinov2", model_name).to(device).eval()
    x = _TF(img).unsqueeze(0).to(device)
    out = _MODEL.forward_features(x)
    cls = out["x_norm_clstoken"]
    pt = out["x_norm_patchtokens"]
    d, side = pt.shape[-1], int(pt.shape[1] ** 0.5)
    pt = pt.transpose(1, 2).reshape(1, d, side, side)
    pt = F.adaptive_avg_pool2d(pt, grid).flatten(2).transpose(1, 2)
    # round-trip through fp16 to match the stored training features
    return cls.half().float(), pt.half().float()

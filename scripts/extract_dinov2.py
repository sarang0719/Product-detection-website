"""Extract DINOv2 CLS + pooled patch tokens for COCO images, once, to HDF5.

Example (Karpathy split json from https://cs.stanford.edu/people/karpathy/deepimagesent/):
    python scripts/extract_dinov2.py \
        --karpathy_json data/dataset_coco.json --coco_root data/coco \
        --split test --out features/dinov2_vitb14_test.h5

Storage, ViT-B/14, 8x8 pooled grid, float16: about 100 KB per image
(about 12 GB for all 123k COCO images). Use --grid 4 to cut it to about 3 GB.
"""
from __future__ import annotations

import argparse
import json
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DIMS = {"dinov2_vits14": 384, "dinov2_vitb14": 768, "dinov2_vitl14": 1024, "dinov2_vitg14": 1536}


class KarpathyImages(Dataset):
    def __init__(self, karpathy_json, coco_root, splits, size):
        data = json.load(open(karpathy_json))["images"]
        want = set(splits)
        # Karpathy "restval" images are part of training
        self.items = [
            (str(im["cocoid"]), os.path.join(coco_root, im["filepath"], im["filename"]))
            for im in data
            if im["split"] in want
        ]
        self.tf = transforms.Compose(
            [
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        key, path = self.items[i]
        return key, self.tf(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--karpathy_json", required=True)
    ap.add_argument("--coco_root", required=True, help="folder containing train2014/ and val2014/")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="dinov2_vitb14", choices=list(DIMS))
    ap.add_argument("--size", type=int, default=224, help="must be a multiple of 14")
    ap.add_argument("--grid", type=int, default=8, help="patch grid is average-pooled to grid x grid")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    assert args.size % 14 == 0

    splits = ["train", "restval"] if args.split == "train" else [args.split]
    ds = KarpathyImages(args.karpathy_json, args.coco_root, splits, args.size)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("facebookresearch/dinov2", args.model).to(device).eval()
    if device == "cuda":
        model = model.half()

    n, d, g = len(ds), DIMS[args.model], args.grid
    side = args.size // 14
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with h5py.File(args.out, "w") as f:
        f.attrs.update(model=args.model, size=args.size, grid=g)
        cls_ds = f.create_dataset("cls", (n, d), dtype="float16")
        pat_ds = f.create_dataset("patches", (n, g * g, d), dtype="float16", chunks=(1, g * g, d))
        key_ds = f.create_dataset("keys", (n,), dtype=h5py.string_dtype("utf-8"))
        row = 0
        with torch.no_grad():
            for keys, imgs in dl:
                imgs = imgs.to(device, non_blocking=True)
                if device == "cuda":
                    imgs = imgs.half()
                out = model.forward_features(imgs)
                cls = out["x_norm_clstoken"]                       # (B, D)
                pt = out["x_norm_patchtokens"]                      # (B, side*side, D)
                pt = pt.transpose(1, 2).reshape(-1, d, side, side)
                pt = F.adaptive_avg_pool2d(pt.float(), g).flatten(2).transpose(1, 2)  # (B, g*g, D)
                b = cls.shape[0]
                cls_ds[row : row + b] = cls.float().cpu().numpy().astype(np.float16)
                pat_ds[row : row + b] = pt.cpu().numpy().astype(np.float16)
                key_ds[row : row + b] = list(keys)
                row += b
                print(f"\r{row}/{n}", end="", flush=True)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

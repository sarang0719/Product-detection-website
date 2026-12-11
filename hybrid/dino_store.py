"""Read pre-extracted DINOv2 features (written by scripts/extract_dinov2.py).

HDF5 layout, one file per split:
    /cls      (num_images, D)       float16
    /patches  (num_images, G*G, D)  float16
    /keys     (num_images,)         utf-8 image keys (COCO image id as a string)
"""
from __future__ import annotations

import h5py
import numpy as np
import torch


class DinoStore:
    def __init__(self, *h5_paths: str, in_memory_cls: bool = True):
        self.files = []
        self.index: dict[str, tuple[int, int]] = {}
        for fi, path in enumerate(h5_paths):
            f = h5py.File(path, "r")
            self.files.append(f)
            keys = [k.decode() if isinstance(k, bytes) else str(k) for k in f["keys"][:]]
            for row, k in enumerate(keys):
                self.index[k] = (fi, row)
        self.cls_cache = [f["cls"][:] for f in self.files] if in_memory_cls else None
        self.dim = self.files[0]["cls"].shape[-1]
        self.num_patches = self.files[0]["patches"].shape[1]

    def __contains__(self, key) -> bool:
        return self._norm(key) in self.index

    @staticmethod
    def _norm(key) -> str:
        key = str(key)
        # Oscar sometimes stores keys like "COCO_val2014_000000391895"
        if key.startswith("COCO_"):
            key = str(int(key.rsplit("_", 1)[-1]))
        return key

    def get(self, keys, device="cpu", with_patches: bool = True):
        cls_list, patch_list = [], []
        for k in keys:
            nk = self._norm(k)
            if nk not in self.index:
                raise KeyError(f"No DINOv2 features for image key {k!r} (normalised {nk!r})")
            fi, row = self.index[nk]
            cls = self.cls_cache[fi][row] if self.cls_cache is not None else self.files[fi]["cls"][row]
            cls_list.append(cls)
            if with_patches:
                patch_list.append(self.files[fi]["patches"][row])
        cls_t = torch.from_numpy(np.stack(cls_list)).float().to(device, non_blocking=True)
        patches_t = (
            torch.from_numpy(np.stack(patch_list)).float().to(device, non_blocking=True)
            if with_patches
            else None
        )
        return cls_t, patches_t

    def coverage(self, keys) -> float:
        keys = list(keys)
        return sum(1 for k in keys if k in self) / max(1, len(keys))

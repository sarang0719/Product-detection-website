"""Small helpers that plug the hybrid fusion into microsoft/Oscar's run_captioning.py.

scripts/run_oscar.py applies these hooks to the upstream entrypoint in memory.
"""
from __future__ import annotations

import argparse

from .dino_store import DinoStore
from .fusion import FUSION_MODES, HybridCaptioner, HybridFusion, count_params

_STORE: DinoStore | None = None


def add_hybrid_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("hybrid VinVL-DINOv2")
    g.add_argument("--fusion_mode", default="none", choices=FUSION_MODES,
                   help="'none' = plain VinVL baseline through the same code path")
    g.add_argument("--dino_h5", nargs="*", default=[],
                   help="DINOv2 feature files from scripts/extract_dinov2.py (all splits used)")
    g.add_argument("--dino_dim", type=int, default=768)
    g.add_argument("--fusion_hidden", type=int, default=768)
    g.add_argument("--fusion_heads", type=int, default=8)
    g.add_argument("--fusion_dropout", type=float, default=0.1)


def wrap_model(args, oscar_model):
    """Call right after the Oscar model is created / loaded."""
    global _STORE
    fusion = HybridFusion(
        dino_dim=args.dino_dim,
        hidden=args.fusion_hidden,
        heads=args.fusion_heads,
        dropout=args.fusion_dropout,
        mode=args.fusion_mode,
    )
    import os
    import torch

    # when evaluating a saved hybrid checkpoint, restore the trained fusion weights
    ckpt = (args.model_name_or_path if args.do_train else args.eval_model_dir) or ""
    path = os.path.join(ckpt, "hybrid_fusion.pt")
    if ckpt and os.path.exists(path):
        blob = torch.load(path, map_location="cpu")
        if blob["mode"] != args.fusion_mode:
            raise ValueError("Checkpoint fusion mode mismatch")
        if args.fusion_mode != "none":
            fusion.load_state_dict(blob["state_dict"])
        print(f"[hybrid] loaded fusion weights from {path}")

    elif args.fusion_mode != "none" and (not args.do_train or args.scst):
        raise FileNotFoundError(path)

    if args.fusion_mode != "none":
        if not args.dino_h5:
            raise ValueError("--dino_h5 is required when --fusion_mode is not 'none'")
        _STORE = DinoStore(*args.dino_h5)
        print(f"[hybrid] mode={args.fusion_mode} fusion params={count_params(fusion):,} "
              f"dino images={len(_STORE.index):,}")
    return HybridCaptioner(oscar_model, fusion)


def add_dino_inputs(inputs: dict, img_keys, args, device) -> dict:
    """Call right before `model(**inputs)` in the train, SCST and test loops."""
    if args.fusion_mode == "none":
        return inputs
    cls, patches = _STORE.get(img_keys, device=device,
                              with_patches=args.fusion_mode == "gate_xattn")
    inputs["dino_cls"] = cls
    if patches is not None:
        inputs["dino_patches"] = patches
    return inputs

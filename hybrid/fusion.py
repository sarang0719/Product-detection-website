"""
Hybrid VinVL-DINOv2 feature fusion.

VinVL gives up to 50 region features per image, each 2048-d appearance + 6-d box
position (2054-d total, the `img_feats` tensor Oscar+ expects).
DINOv2 gives one global CLS token and a grid of patch tokens.

The fusion module enriches every VinVL region with DINOv2 scene context and
returns a tensor with the SAME shape as the input (B, N, 2054). Oscar+ therefore
needs no architectural change, and the baseline and hybrid share one code path.

    regions --proj--> r ------------------------------+
    DINOv2 CLS --proj--> c --[gate(r, c)]--> g*c -----+--> ctx --out--> delta
    DINOv2 patches --proj--> P --[cross-attn(r, P)]---+
    fused_regions = regions + delta        (position part is left untouched)

`out` is zero-initialised, so at step 0 the hybrid model is exactly the VinVL
baseline and can only move away from it if DINOv2 helps.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FUSION_MODES = ("none", "cls_add", "gate", "gate_xattn")


class HybridFusion(nn.Module):
    def __init__(
        self,
        region_dim: int = 2048,
        pos_dim: int = 6,
        dino_dim: int = 768,
        hidden: int = 768,
        heads: int = 8,
        dropout: float = 0.1,
        mode: str = "gate_xattn",
    ):
        super().__init__()
        if mode not in FUSION_MODES:
            raise ValueError(f"mode must be one of {FUSION_MODES}, got {mode!r}")
        self.mode = mode
        self.region_dim = region_dim
        self.pos_dim = pos_dim

        self.settings = dict(region_dim=region_dim, pos_dim=pos_dim, dino_dim=dino_dim,
                             hidden=hidden, heads=heads, dropout=dropout, mode=mode)
        if mode == "none":
            return
        self.r_proj = nn.Linear(region_dim, hidden)
        self.c_proj = nn.Linear(dino_dim, hidden)
        self.gate = nn.Linear(2 * hidden, hidden)

        self.p_proj = nn.Linear(dino_dim, hidden)
        self.ln_q = nn.LayerNorm(hidden)
        self.ln_kv = nn.LayerNorm(hidden)
        self.xattn = nn.MultiheadAttention(hidden, heads, dropout=dropout)

        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, region_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # bias the gate towards "mostly closed" at the start
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(
        self,
        img_feats: torch.Tensor,          # (B, N, region_dim + pos_dim)
        dino_cls: torch.Tensor,           # (B, dino_dim)
        dino_patches: torch.Tensor | None = None,  # (B, P, dino_dim)
        region_mask: torch.Tensor | None = None,   # (B, N) 1 = real region, 0 = padding
    ) -> torch.Tensor:
        if self.mode == "none":
            return img_feats

        regions = img_feats[..., : self.region_dim]
        pos = img_feats[..., self.region_dim :]
        dtype = regions.dtype

        r = self.r_proj(regions)
        c = self.c_proj(dino_cls.to(dtype)).unsqueeze(1).expand_as(r)

        if self.mode == "cls_add":
            ctx = c
        else:
            g = torch.sigmoid(self.gate(torch.cat([r, c], dim=-1)))
            ctx = g * c

        if self.mode == "gate_xattn":
            if dino_patches is None:
                raise ValueError("gate_xattn mode needs dino_patches")
            kv = self.ln_kv(self.p_proj(dino_patches.to(dtype)))
            attn, _ = self.xattn(self.ln_q(r).transpose(0, 1), kv.transpose(0, 1),
                                  kv.transpose(0, 1), need_weights=False)
            ctx = ctx + attn.transpose(0, 1)

        delta = self.out(self.drop(ctx))
        if region_mask is not None:
            delta = delta * region_mask.unsqueeze(-1).to(delta.dtype)
        else:
            # Oscar pads missing regions with zero vectors: keep them zero
            delta = delta * (regions.abs().sum(-1, keepdim=True) > 0).to(delta.dtype)

        return torch.cat([regions + delta, pos], dim=-1)


class HybridCaptioner(nn.Module):
    """Wraps Oscar+'s BertForImageCaptioning so its training/decoding loop is unchanged.

    Call it exactly like the Oscar model, plus two extra keyword arguments:
    `dino_cls` and `dino_patches`. They are consumed here and never reach Oscar.
    """

    def __init__(self, oscar_model: nn.Module, fusion: HybridFusion):
        super().__init__()
        self.oscar = oscar_model
        self.fusion = fusion

    @property
    def config(self):
        return self.oscar.config

    def forward(self, *args, **kwargs):
        dino_cls = kwargs.pop("dino_cls", None)
        dino_patches = kwargs.pop("dino_patches", None)
        if self.fusion.mode != "none":
            if dino_cls is None:
                raise ValueError("HybridCaptioner needs dino_cls (and dino_patches for gate_xattn)")
            kwargs["img_feats"] = self.fusion(kwargs["img_feats"], dino_cls, dino_patches)
        return self.oscar(*args, **kwargs)

    # Oscar's save_checkpoint() calls model.save_pretrained(dir)
    def save_pretrained(self, save_dir: str):
        import os

        self.oscar.save_pretrained(save_dir)
        torch.save(
            {"settings": self.fusion.settings, "state_dict": self.fusion.state_dict(), "mode": self.fusion.mode},
            os.path.join(save_dir, "hybrid_fusion.pt"),
        )

    @classmethod
    def from_pretrained(cls, oscar_cls, ckpt_dir: str, fusion_kwargs: dict | None = None, **oscar_kwargs):
        import os

        oscar = oscar_cls.from_pretrained(ckpt_dir, **oscar_kwargs)
        path = os.path.join(ckpt_dir, "hybrid_fusion.pt")
        fusion_kwargs = dict(fusion_kwargs or {})
        state = None
        if os.path.exists(path):
            blob = torch.load(path, map_location="cpu")
            fusion_kwargs = {**blob.get("settings", {}), **fusion_kwargs}
            fusion_kwargs.setdefault("mode", blob["mode"])
            if fusion_kwargs["mode"] != blob["mode"]:
                raise ValueError("Checkpoint fusion mode mismatch")
            state = blob["state_dict"]
        else:
            fusion_kwargs.setdefault("mode", "none")
        fusion = HybridFusion(**fusion_kwargs)
        if state is not None and fusion.mode != "none":
            fusion.load_state_dict(state)
        return cls(oscar, fusion)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

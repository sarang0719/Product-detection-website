# Hybrid VinVL-DINOv2 Feature Fusion for Image Captioning

**Goal:** improve on the VinVL baseline (Zhang et al., CVPR 2021) for COCO captioning by
enriching VinVL's object-level region features with DINOv2's global scene features.

| Base paper target, COCO Karpathy test (Oscar+ Base w/ VinVL) | B@4 | METEOR | CIDEr | SPICE |
|---|---|---|---|---|
| Cross-entropy (main target)       | 38.2 | 30.3 | 129.3 | 23.6 |
| CIDEr optimisation (stretch goal) | 40.9 | 30.9 | 140.4 | 25.1 |

ROUGE-L isn't reported on this split, so you get it from your own reproduced baseline.

## Method

```
image ─┬─ VinVL X152-C4 detector ─> 50 regions x (2048 + 6 pos) + object tags ─┐
       │                                                                       ├─ HybridFusion ─> Oscar+ BERT ─> caption
       └─ DINOv2 ViT-B/14 ────────> CLS (768) + 8x8 patch tokens (64 x 768) ──┘
```

`hybrid/fusion.py` → `HybridFusion` (four modes, also used for the ablation table):

| mode | what it adds to every region |
|---|---|
| `none` | nothing: the VinVL baseline |
| `cls_add` | projected DINOv2 CLS |
| `gate` | σ(W[r; c]) ⊙ c: an adaptive gate decides how much scene context each region takes |
| `gate_xattn` | gate + cross-attention from regions to the DINOv2 patch grid (**proposed**) |

The output layer is zero-initialised, so training starts exactly at the baseline.
The 6-d box positions pass through unchanged. Oscar+ itself is not modified.

## Steps

1. **Environment:** clone `microsoft/Oscar` and follow its INSTALL.md (it needs an older PyTorch and apex). Then `pip install -r requirements.txt`. Install Java for METEOR and SPICE.
2. **Data:** from the VinVL `MODEL_ZOO.md` in the Oscar repo, download:
   - the `coco_caption` dataset folder (VinVL region features and tags, Karpathy split)
   - the `image_captioning/pretrained_base` checkpoint

   You also need the COCO 2014 images and Karpathy's `dataset_coco.json`. If the Azure links are dead, extract the features yourself with `microsoft/scene_graph_benchmark` (VinVL X152-C4).
3. **DINOv2 features** (runs once, about 1 GPU-hour for all of COCO on ViT-B):
   ```bash
   for s in train val test; do
     python scripts/extract_dinov2.py --karpathy_json data/dataset_coco.json \
       --coco_root data/coco --split $s --out features/dinov2_vitb14_$s.h5
   done
   ```
4. **Patch Oscar:** about 10 lines; see `docs/OSCAR_PATCH.md`.
5. **Train:**
   ```bash
   bash scripts/train.sh baseline
   bash scripts/train.sh hybrid gate_xattn
   ```
   Then train `cls_add` and `gate` for the ablations, and repeat the main two with `SEED=1`/`SEED=2`.
6. **Test and score:**
   ```bash
   bash scripts/test.sh <ckpt> <mode>
   python scripts/evaluate.py --karpathy_json data/dataset_coco.json \
       --pred baseline=<...tsv> --pred hybrid=<...tsv>
   ```
   This writes `results/results.json`, which the website shows.
7. **Optional SCST stage:** compare against 140.4 CIDEr (see the end of `scripts/train.sh`).
8. **Demo API for the website:**
   ```bash
   uvicorn demo.serve:app --port 8000
   cloudflared tunnel --url http://localhost:8000
   ```
   Paste the HTTPS URL into the website's demo panel.

## Compute

- **Full run:** 30 epochs at batch 256 is about 1.5–2 days on one A100 per model.
- **Cheaper:** train both models for 10 epochs, or freeze the first 6 BERT layers.

Either way, keep the settings identical for baseline and hybrid.

## Reporting checklist

- [ ] Paper numbers, **your reproduced baseline** and the hybrid, in one table, all five metrics
- [ ] Mean ± std over 3 seeds for baseline and `gate_xattn`
- [ ] Ablation: `none` / `cls_add` / `gate` / `gate_xattn`
- [ ] 10–20 qualitative examples where the captions differ
- [ ] Extra parameters (`count_params`) and inference latency

"""Score caption predictions with BLEU-1..4, METEOR, ROUGE-L, CIDEr and SPICE.

Writes results/results.json, which the project website reads.

    python scripts/evaluate.py \
        --karpathy_json data/dataset_coco.json \
        --pred baseline=output/baseline/pred.test.tsv \
        --pred hybrid=output/hybrid/pred.test.tsv \
        --out results/results.json

Prediction files: Oscar's `pred.*.tsv` (image_key \t json list [{"caption": ...}])
or a COCO-style json list [{"image_id": ..., "caption": ...}].
SPICE and METEOR need Java 8+ on PATH.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.spice.spice import Spice
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

# VinVL paper, Table 7, COCO Karpathy test (Oscar+ w/ VinVL, single model)
PAPER = {
    "vinvl_base_xe":    {"BLEU-4": 38.2, "METEOR": 30.3, "ROUGE-L": None, "CIDEr": 129.3, "SPICE": 23.6},
    "vinvl_base_cider": {"BLEU-4": 40.9, "METEOR": 30.9, "ROUGE-L": None, "CIDEr": 140.4, "SPICE": 25.1},
    "vinvl_large_xe":   {"BLEU-4": 38.5, "METEOR": 30.4, "ROUGE-L": None, "CIDEr": 130.8, "SPICE": 23.4},
    "vinvl_large_cider":{"BLEU-4": 41.0, "METEOR": 31.1, "ROUGE-L": None, "CIDEr": 140.9, "SPICE": 25.2},
}


def norm_key(k) -> str:
    k = str(k)
    return str(int(k.rsplit("_", 1)[-1])) if k.startswith("COCO_") else k


def load_refs(karpathy_json, split):
    refs = {}
    for im in json.loads(Path(karpathy_json).read_text())["images"]:
        if im["split"] == split:
            refs[str(im["cocoid"])] = [{"caption": s["raw"]} for s in im["sentences"]]
    return refs


def load_preds(path):
    preds = {}

    def add(key, caption):
        key = norm_key(key)
        if key in preds or not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Duplicate or empty prediction for {key}")
        preds[key] = [{"caption": caption}]
    if path.endswith(".tsv"):
        for line in Path(path).read_text().splitlines():
            key, caps = line.rstrip("\n").split("\t")
            add(key, json.loads(caps)[0]["caption"])
    else:
        for p in json.loads(Path(path).read_text()):
            add(p["image_id"], p["caption"])
    return preds


def score(refs, preds):
    if not refs or refs.keys() != preds.keys():
        raise ValueError(f"Expected a nonempty split with exactly one caption per image. "
                         f"Missing {len(refs.keys()-preds.keys())}, extra {len(preds.keys()-refs.keys())}")
    keys = list(refs)
    tok = PTBTokenizer()
    gts = tok.tokenize({k: refs[k] for k in keys})
    res = tok.tokenize({k: preds[k] for k in keys})
    out = {}
    b, _ = Bleu(4).compute_score(gts, res)
    for i, v in enumerate(b, 1):
        out[f"BLEU-{i}"] = round(100 * v, 2)
    out["METEOR"] = round(100 * Meteor().compute_score(gts, res)[0], 2)
    out["ROUGE-L"] = round(100 * Rouge().compute_score(gts, res)[0], 2)
    out["CIDEr"] = round(100 * Cider().compute_score(gts, res)[0], 2)
    out["SPICE"] = round(100 * Spice().compute_score(gts, res)[0], 2)
    out["num_images"] = len(keys)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--karpathy_json", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()

    refs = load_refs(args.karpathy_json, args.split)
    results = json.loads(Path(args.out).read_text()) if os.path.exists(args.out) else {}
    results["paper"] = PAPER
    results.setdefault("runs", {})
    for item in args.pred:
        name, path = item.split("=", 1)
        print(f"scoring {name} ...")
        results["runs"][name] = score(refs, load_preds(path))
        print("  ", results["runs"][name])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

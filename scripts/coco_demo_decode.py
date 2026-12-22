"""Caption one cached image with the matching pair of VinVL checkpoints."""
import argparse
import json
from pathlib import Path
import time

import torch

from scripts.coco_model import BASE, DEVICE, BertTokenizer, batch_beam_transfers, build_model, generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('features', type=Path)
    parser.add_argument('checkpoints', type=Path)
    args = parser.parse_args()
    visual = torch.load(args.features, map_location='cpu', weights_only=True)
    tokenizer = BertTokenizer.from_pretrained(str(BASE), do_lower_case=True)
    if DEVICE == 'mps':
        batch_beam_transfers()
    captions = {}
    for key, mode in [('baseline', 'none'), ('hybrid', 'gate_xattn')]:
        model = build_model(mode, args.checkpoints / mode).eval()
        start = time.monotonic()
        caption = generate(model, tokenizer, [visual])[0]
        captions[key] = {'caption': caption, 'latency_ms': round((time.monotonic() - start) * 1000)}
        del model
    print(json.dumps({'captions': captions, 'mode': 'vinvl_coco', 'tags': visual['tags']}))


if __name__ == '__main__':
    main()

"""Cache real X152-C4 region vectors and DINOv2 ViT-B/14 tokens on the same image."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from transformers import Dinov2Model
from demo.vinvl_detector import pack_regions
from scripts.coco_images import ROOT

DETECTOR = Path('data/vinvl_detector')
SOURCE = DETECTOR / 'scene_graph_benchmark-main'
sys.path.insert(0, str(SOURCE.resolve()))


def detector(device):
    from maskrcnn_benchmark.config import cfg as defaults
    from maskrcnn_benchmark.data.transforms import build_transforms
    from scene_graph_benchmark.AttrRCNN import AttrRCNN
    from scene_graph_benchmark.config import sg_cfg
    cfg = defaults.clone()
    cfg.set_new_allowed(True)
    cfg.merge_from_other_cfg(sg_cfg)
    cfg.set_new_allowed(False)
    cfg.merge_from_file(str(SOURCE/'sgg_configs/vgattr/vinvl_x152c4.yaml'))
    cfg.MODEL.DEVICE = device
    cfg.MODEL.ROI_HEADS.NMS_FILTER = 2
    cfg.TEST.IGNORE_BOX_REGRESSION = True
    cfg.TEST.OUTPUT_FEATURE = True
    cfg.freeze()
    model = AttrRCNN(cfg)
    state = torch.load(DETECTOR/'vinvl_vg_x152c4.pth', map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('module.'): v for k,v in state.items()}, strict=True)
    model.to(device)
    labels = json.loads((DETECTOR/'VG-SGG-dicts-vgoi6-clipped.json').read_text())['label_to_idx']
    return model.eval(), build_transforms(cfg, is_train=False), {v:k for k,v in labels.items()}


class Extractor:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
        self.model, self.transform, self.labels = detector(self.device)
        self.dino = Dinov2Model.from_pretrained('data/dinob').to(self.device).eval()
        self.preprocess = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                            T.ToTensor(), T.Normalize((.485,.456,.406),(.229,.224,.225))])

    @torch.inference_mode()
    def encode(self, image):
        x, _ = self.transform(image, None)
        result = self.model(x.to(self.device))[0].to('cpu').resize(image.size).convert('xyxy')
        regions, tags = pack_regions(result.get_field('box_features'), result.bbox,
                                     result.get_field('scores'), result.get_field('labels'),
                                     self.labels, image.size)
        tokens = self.dino(self.preprocess(image)[None].to(self.device)).last_hidden_state.cpu()
        grid = tokens[:, 1:].transpose(1, 2).reshape(1, 768, 16, 16)
        patches = F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)[0]
        return dict(regions=regions, tags=tags, cls=tokens[0, 0].clone(), patches=patches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['train', 'test', 'both'], default='both')
    parser.add_argument('--fp16-cache', action='store_true')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if (args.image is None) != (args.output is None):
        parser.error('--image and --output must be supplied together')
    extractor = Extractor()
    if args.image:
        with Image.open(args.image) as raw:
            torch.save(extractor.encode(raw.convert('RGB')), args.output)
        return
    cache = ROOT/'features'
    cache.mkdir(exist_ok=True)
    for i, row in enumerate(json.loads((ROOT/'manifest.json').read_text())):
        if args.split not in ('both', row['split']):
            continue
        path = cache / f"{row['id']}.pt"
        if path.exists():
            continue
        with Image.open(ROOT / row['image']) as raw:
            visual = extractor.encode(raw.convert('RGB'))
        if args.fp16_cache:
            for key in ('regions', 'cls', 'patches'):
                visual[key] = visual[key].half()
        torch.save(visual, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        if i % 8 == 0:
            print(i+1, row['id'], visual['regions'].shape, visual['tags'][:90], flush=True)


if __name__ == '__main__':
    main()

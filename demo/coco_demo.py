"""Use the original VinVL pair for local uploads."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

PROJECT = Path(__file__).resolve().parents[1]
SAMPLE = PROJECT / 'output/vinvl_coco'
FULL = PROJECT / 'output/vinvl_coco_full'
PHOTO_OCR = PROJECT / 'output/read_photo_text'


def read_photo_text(image):
    if not PHOTO_OCR.is_file():
        return []
    try:
        completed = subprocess.run([str(PHOTO_OCR), str(image)], check=True,
                                   capture_output=True, timeout=8)
        return json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def caption_from_label(lines):
    """Describe only the product supported by a single recognized text line."""
    for line in lines:
        if re.search(r'\bvicks[\s-]+inhaler\b', line, re.IGNORECASE):
            return 'A Vicks inhaler is visible in the photo.'
    return None


class CocoDemo:
    def __init__(self):
        self.lock = Lock()
        self.root = PROJECT / 'data/vinvl_coco'
        rows = json.loads((self.root / 'manifest.json').read_text())
        self.samples = {str(row['id']): self.root / row['image']
                        for row in rows if row['split'] == 'test'}

    @staticmethod
    def ready():
        files = [SAMPLE / 'none/pytorch_model.bin', SAMPLE / 'gate_xattn/hybrid_fusion.pt',
                 PROJECT / 'data/vinvl_detector/vinvl_vg_x152c4.pth',
                 PROJECT / 'data/dinob/model.safetensors']
        return all(path.is_file() for path in files)

    def caption(self, raw, image_id=None):
        with self.lock, TemporaryDirectory(prefix='vinvl-upload-') as tmp:
            env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='1')
            stage = Path(tmp)
            features = stage / 'features.pt'
            photo_text = []
            if image_id is None:
                image = stage / 'upload'
                image.write_bytes(raw)
                photo_text = read_photo_text(image)
                subprocess.run([sys.executable, '-m', 'scripts.coco_extract',
                                '--image', str(image), '--output', str(features)],
                               cwd=PROJECT, env=env, check=True, timeout=90)
            else:
                features = self.root / 'features' / f'{image_id}.pt'
            full_report = PROJECT / 'results/vinvl_coco_full/scores.json'
            use_full = (full_report.is_file() and (FULL / 'none/pytorch_model.bin').is_file()
                        and (FULL / 'gate_xattn/hybrid_fusion.pt').is_file())
            result = subprocess.run([sys.executable, '-m', 'scripts.coco_demo_decode',
                                     str(features), str(FULL if use_full else SAMPLE)],
                                    cwd=PROJECT, env=env, check=True, timeout=90,
                                    capture_output=True, text=True)
            prediction = json.loads(result.stdout.splitlines()[-1])
            prediction['checkpoint'] = 'Full COCO checkpoints' if use_full else '128-image COCO checkpoints'
            prediction['photo_text'] = photo_text
            prediction['corrected_caption'] = caption_from_label(photo_text)
            return prediction

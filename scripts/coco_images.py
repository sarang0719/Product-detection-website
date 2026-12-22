"""Download a seeded, disjoint Karpathy sample using the COCO public image bucket."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from PIL import Image

ROOT = Path(os.getenv('VINVL_COCO_ROOT', 'data/vinvl_coco'))
ANNOTATIONS = Path('data/vinvl_coco')


def download(row, root=ROOT):
    path = root / row['image']
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        tmp = path.with_suffix('.part')
        url = 'https://s3.amazonaws.com/images.cocodataset.org/' + row['image']
        subprocess.run([
            'curl', '-fsSL', '--retry', '6', '--retry-all-errors',
            '--retry-max-time', '180', '--connect-timeout', '10', '--max-time', '45', url, '-o', tmp,
        ], check=True)
        with Image.open(tmp) as im:
            im.verify()
        tmp.replace(path)


def prepare(train, test, download_split, full=False):
    selected = []
    for split, count in [('train', train), ('test', test)]:
        groups = {}
        for row in json.loads((ANNOTATIONS / f'{split}.json').read_text()):
            caption = row['caption']
            groups.setdefault(row['image'], []).extend(caption if isinstance(caption, list) else [caption])
        paths = sorted(groups)
        if full:
            expected = 113287 if split == 'train' else 5000
            if len(paths) != expected:
                raise ValueError(f'Expected {expected} {split} images, found {len(paths)}')
        else:
            paths = random.Random(42).sample(paths, count)
        for path in paths:
            selected.append(dict(image=path, split=split, captions=groups[path], id=int(Path(path).stem.split('_')[-1])))
    if len({row['id'] for row in selected}) != len(selected):
        raise ValueError('COCO image IDs overlap between train and test')
    ROOT.mkdir(exist_ok=True, parents=True)
    manifest = ROOT / 'manifest.json'
    manifest.write_text(json.dumps(selected, separators=(',', ':')))
    print(f'Wrote {len(selected)} image records to {manifest}', flush=True)
    rows = [row for row in selected if download_split in ('both', row['split'])]
    if rows:
        with ThreadPoolExecutor(max_workers=12) as pool:
            for index, _ in enumerate(pool.map(download, rows), start=1):
                if index % 500 == 0:
                    print(f'Images ready {index}/{len(rows)}', flush=True)
        fingerprints = {hashlib.sha256((ROOT / row['image']).read_bytes()).digest() for row in rows}
        if len(fingerprints) != len(rows):
            raise ValueError('Duplicate COCO image files in the selected splits')
        print(f'Verified {len(rows)} distinct image files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=int, default=128)
    parser.add_argument('--test', type=int, default=128)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--download', choices=['both', 'train', 'test', 'none'], default='both')
    args = parser.parse_args()
    if args.full and ROOT.resolve() == ANNOTATIONS.resolve():
        parser.error('Set VINVL_COCO_ROOT to a separate location for the full dataset')
    prepare(args.train, args.test, args.download, args.full)

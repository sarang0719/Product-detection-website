"""Train both Oscar variants on each rolling shard of the full Karpathy split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from scripts.coco_images import ROOT, download
from scripts.coco_model import (
    BASE, OUT, RESULTS, BertTokenizer, CaptionTensorizer, build_model, chunks, make_optimizer, train_batches,
)

MODES = ('none', 'gate_xattn')
SHARD_SIZE = 512
STORAGE_LIMIT = 15_000_000_000
WRITE_HEADROOM = 4_000_000_000


def check_storage():
    bytes_used = sum(file.stat().st_size for root in (ROOT, OUT, RESULTS)
                     for file in root.rglob('*') if file.is_file() and not file.is_symlink())
    if bytes_used + WRITE_HEADROOM > STORAGE_LIMIT:
        raise RuntimeError(f'Full-run data uses {bytes_used / 1e9:.2f} GB. '
                           'Stopped before staging a shard and writing its checkpoint.')



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    if ROOT.resolve() == Path('data/vinvl_coco').resolve() or OUT.resolve() == Path('output/vinvl_coco').resolve():
        parser.error('Set VINVL_COCO_ROOT and VINVL_COCO_OUTPUT to full-run directories')
    rows = json.loads((ROOT / 'manifest.json').read_text())
    train_rows = [row for row in rows if row['split'] == 'train']
    test_ids = {row['id'] for row in rows if row['split'] == 'test'}
    train_ids = {row['id'] for row in train_rows}
    if len(train_rows) != 113287 or len(train_ids) != 113287 or len(test_ids) != 5000 or train_ids & test_ids:
        parser.error('The full, disjoint Karpathy splits are required')
    random.Random(42).shuffle(train_rows)
    OUT.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    models = {mode: build_model(mode) for mode in MODES}
    optimizers = {mode: make_optimizer(models[mode]) for mode in MODES}
    tokenizer = BertTokenizer.from_pretrained(str(BASE), do_lower_case=True)
    tensorizer = CaptionTensorizer(tokenizer, max_img_seq_length=50, max_seq_length=70, max_seq_a_length=40)
    totals = {mode: [0., 0, 0] for mode in MODES}
    completed = 0
    checkpoint = OUT / 'rolling-training.pt'
    pending = OUT / 'rolling-training.part'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['batch_size'] != args.batch_size or state['shard_size'] != SHARD_SIZE:
            parser.error('Resume requires the same batch and shard size')
        completed, totals = state['completed'], state['totals']
        for mode in MODES:
            models[mode].load_state_dict(state['models'][mode])
            optimizers[mode].load_state_dict(state['optimizers'][mode])
        del state
        print(f'Resuming after {completed:,} training images', flush=True)

    for index, shard in enumerate(chunks(train_rows, SHARD_SIZE)):
        offset = index * SHARD_SIZE
        if offset < completed:
            continue
        check_storage()
        print(f'Staging training images {offset+1:,}–{offset+len(shard):,} / {len(train_rows):,}', flush=True)
        with TemporaryDirectory(prefix='train-shard-', dir=ROOT) as name:
            directory = Path(name)
            (directory / 'manifest.json').write_text(json.dumps(shard))
            with ThreadPoolExecutor(max_workers=12) as pool:
                for _ in pool.map(partial(download, root=directory), shard):
                    pass
            env = dict(os.environ, VINVL_COCO_ROOT=str(directory.resolve()))
            subprocess.run([sys.executable, '-m', 'scripts.coco_extract', '--fp16-cache'], env=env, check=True)
            features = {row['id']: torch.load(directory/'features'/f"{row['id']}.pt", weights_only=True)
                        for row in shard}
            records = [(row['id'], caption) for row in shard for caption in row['captions']]
            random.Random(4200+index).shuffle(records)
            for mode in MODES:
                random.seed(4200+index)
                torch.manual_seed(4200+index)
                measurements = train_batches(models[mode], optimizers[mode], tensorizer,
                                             features.__getitem__, records, args.batch_size)
                totals[mode] = [total + value for total, value in zip(totals[mode], measurements)]

        completed = offset+len(shard)
        torch.save({'completed': completed, 'totals': totals, 'batch_size': args.batch_size,
                    'shard_size': SHARD_SIZE, 'models': {k:v.state_dict() for k,v in models.items()},
                    'optimizers': {k:v.state_dict() for k,v in optimizers.items()}}, pending)
        pending.replace(checkpoint)
        print(f'Saved checkpoint after {completed:,} images', flush=True)

    for mode in MODES:
        path = OUT / mode
        path.mkdir(exist_ok=True)
        model = models[mode]
        model.save_pretrained(str(path))
        tokenizer.save_pretrained(str(path))
        loss, correct, tokens = totals[mode]
        history = [dict(epoch=1, loss=loss/tokens, masked_accuracy=100*correct/tokens)]
        (path / 'history.json').write_text(json.dumps(history))


if __name__ == '__main__':
    main()

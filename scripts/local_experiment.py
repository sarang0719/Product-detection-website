"""Run from the repository root with python -m scripts.local_experiment."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

from hybrid.fusion import FUSION_MODES
from hybrid.local import LocalCaptioner


def rows(split, count):
    data = next(pq.ParquetFile(f'data/{split}.parquet').iter_batches(batch_size=count)).to_pylist()
    if len(data) != count:
        raise ValueError(f'Only {len(data)} rows available for {split}')
    return [(r['image']['bytes'], [r[f'caption_{i}'] for i in range(5)]) for r in data]


def score(refs, captions):
    def clean(s):
        return ' '.join(re.findall(r"\w+(?:'\w+)?", s.lower()))
    gts = {i: list(map(clean, r)) for i, r in enumerate(refs)}
    pred = {i: [clean(c)] for i, c in enumerate(captions)}
    if gts.keys() != pred.keys() or any(not v[0] for v in pred.values()):
        raise ValueError('Incomplete predictions')
    bleu, _ = Bleu(4).compute_score(gts, pred, verbose=0)
    scores = {f'BLEU-{i}': b for i, b in enumerate(bleu, 1)}
    scores['ROUGE-L'] = Rouge().compute_score(gts, pred)[0]
    scores['CIDEr'] = Cider().compute_score(gts, pred)[0]
    return {k: round(100 * float(v), 2) for k, v in scores.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', type=int, default=128)
    p.add_argument('--test', type=int, default=1000)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--reuse', action='store_true', help='Evaluate existing adapters with the same training settings')
    args = p.parse_args()
    if min(args.train, args.batch, args.epochs) < 1 or args.test < 2:
        p.error('Use positive sizes and at least two test images')
    train, test = rows('train', args.train), rows('test', args.test)
    hashes = {hashlib.sha256(raw).digest() for raw, _ in train + test}
    if len(hashes) != len(train) + len(test):
        raise ValueError('Duplicate images detected')
    torch.manual_seed(42)
    model = LocalCaptioner(args.device)
    def extract(data):
        batches = []
        for start in range(0, len(data), args.batch):
            ims = [Image.open(io.BytesIO(raw)).convert('RGB') for raw, _ in data[start:start+args.batch]]
            batches.append(tuple(x.cpu() for x in model.encode(ims)))
            print('encoded', start + len(ims), '/', len(data), flush=True)
        return tuple(torch.cat(x) for x in zip(*batches))
    if args.reuse:
        old = json.loads(Path('results/local.json').read_text())
        if any(old[k] != getattr(args, k) for k in ('train', 'batch', 'epochs')):
            p.error('Reuse requires matching training settings')
    else:
        xtrain = extract(train)
    xtest = extract(test)
    report = dict(dataset='jxie/flickr8k', seed=42, **vars(args), runs={})
    output = Path('output/local')
    output.mkdir(parents=True, exist_ok=True)
    refs = [r for _, r in test]
    predictions = [dict(index=i, references=r) for i, r in enumerate(refs)]
    for mode in FUSION_MODES:
        torch.manual_seed(42)
        adapter = model.adapter(mode)
        history = []
        if args.reuse and mode != 'none':
            adapter.load_state_dict(torch.load(output / f'{mode}.pt', map_location=args.device, weights_only=True))
            history = old['runs'][mode]['loss']
        elif mode != 'none':
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.001)
            rng = torch.Generator().manual_seed(42)
            for epoch in range(args.epochs):
                total = tokens = 0
                for idx in torch.randperm(len(train), generator=rng).split(args.batch):
                    features = adapter(*(x[idx].to(args.device) for x in xtrain))
                    loss, _, n = model.supervise(features, [train[i][1][epoch % 5] for i in idx.tolist()])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * n
                    tokens += n
                history.append(round(total / tokens, 4))
                print(mode, epoch + 1, history[-1], flush=True)
            torch.save(adapter.state_dict(), output / f'{mode}.pt')
        adapter.eval()
        captions = []
        correct = tokens = 0
        with torch.no_grad():
            for i in range(0, len(test), args.batch):
                features = adapter(*(x[i:i+args.batch].to(args.device) for x in xtest))
                captions.extend(model.decode(features))
                if i % 80 == 0:
                    print(mode, i, '/', len(test), flush=True)
                _, c, n = model.supervise(features, [r[0] for r in refs[i:i+args.batch]])
                correct += c
                tokens += n
        for row, caption in zip(predictions, captions):
            row[mode] = caption
        report['runs'][mode] = dict(score(refs, captions), accuracy=round(100*correct/tokens, 2),
                                    correct=correct, tokens=tokens, loss=history)
        print(mode, report['runs'][mode], flush=True)
    Path('results/local.json').write_text(json.dumps(report, indent=2))
    Path('results/captions.json').write_text(json.dumps(predictions, indent=2))
    from scripts.plot_local import plot
    plot(report)
    from scripts.compare_captions import compare
    compare()


if __name__ == '__main__':
    main()

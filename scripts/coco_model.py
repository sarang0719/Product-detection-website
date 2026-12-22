"""Fine-tune Oscar+ on VinVL X152-C4 regions, with optional DINOv2 gate and attention."""
from functools import lru_cache
import inspect
import json
import os
import random
import sys
import textwrap
from pathlib import Path

import torch
from torch.utils.data import default_collate

from hybrid.fusion import HybridCaptioner, HybridFusion
from scripts.coco_images import ROOT
from scripts.coco_resume import evaluation_key, run_batches, write_json

sys.path[:0] = [str(Path('data/oscar_deps').resolve()), str(Path('Oscar').resolve())]
from oscar.run_captioning import BertConfig, BertForImageCaptioning, BertTokenizer, CaptionTensorizer
from oscar.modeling.modeling_utils import CaptionPreTrainedModel

BASE = Path('data/vinvl')
OUT = Path(os.getenv('VINVL_COCO_OUTPUT', 'output/vinvl_coco'))
RESULTS = Path(os.getenv('VINVL_COCO_RESULTS', 'results/vinvl_coco'))
DEVICE = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
BATCH = 8
EPOCHS = 2
FIELDS = ('input_ids', 'attention_mask', 'token_type_ids', 'img_feats', 'masked_pos', 'masked_ids')


def build_model(mode, directory=BASE):
    config = BertConfig.from_pretrained(str(directory))
    oscar = BertForImageCaptioning(config)
    oscar.load_state_dict(torch.load(directory/'pytorch_model.bin', map_location='cpu', weights_only=True))
    fusion = HybridFusion(mode=mode)
    if directory != BASE and mode != 'none':
        saved = torch.load(directory/'hybrid_fusion.pt', map_location='cpu', weights_only=True)
        assert saved['mode'] == mode
        fusion.load_state_dict(saved['state_dict'])
    return HybridCaptioner(oscar, fusion).to(DEVICE)


def make_inputs(examples, mode):
    tensors, visuals = zip(*examples)
    inputs = {name: value.to(DEVICE) for name, value in zip(FIELDS, default_collate(tensors))}
    inputs['img_feats'] = inputs['img_feats'].float()
    if mode != 'none':
        inputs['dino_cls'] = torch.stack([v['cls'] for v in visuals]).to(DEVICE)
        inputs['dino_patches'] = torch.stack([v['patches'] for v in visuals]).to(DEVICE)
    return inputs


def example(tensorizer, visual, text=''):
    return tensorizer.tensorize_example(text, visual['regions'], visual['tags']), visual


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start+size]


def make_optimizer(model):
    groups = [dict(params=[p for p in model.oscar.parameters() if p.requires_grad], lr=1e-5)]
    if model.fusion.mode != 'none':
        groups.append(dict(params=model.fusion.parameters(), lr=1e-4))
    return torch.optim.AdamW(groups, weight_decay=.01)


def train_batches(model, optimizer, tensorizer, features, records, batch_size):
    mode = model.fusion.mode
    correct = total = 0
    summed_loss = 0.
    model.train()
    for step, batch in enumerate(chunks(records, batch_size)):
        inputs = make_inputs([example(tensorizer, features(key), caption) for key, caption in batch], mode)
        labels = inputs['masked_ids']
        labels = labels[labels != 0]
        loss, logits = model(**inputs)[:2]
        if not loss.isfinite():
            raise ValueError('Nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        correct += (logits.detach().argmax(1) == labels).sum().item()
        total += len(labels)
        summed_loss += loss.item()*len(labels)
        if step % 50 == 0:
            print(mode, 'step', step, 'loss', round(loss.item(), 3), flush=True)
    optimizer.zero_grad(set_to_none=True)
    return summed_loss, correct, total


def train(mode, train_rows, features, tok, epochs=EPOCHS, batch_size=BATCH):
    torch.manual_seed(42)
    model = build_model(mode)
    tensorizer = CaptionTensorizer(tok, max_img_seq_length=50, max_seq_length=70, max_seq_a_length=40)
    optimizer = make_optimizer(model)
    history = []
    for epoch in range(epochs):
        records = [(row['id'], caption) for row in train_rows for caption in row['captions']]
        random.Random(42+epoch).shuffle(records)
        random.seed(4200+epoch)
        loss, correct, tokens = train_batches(model, optimizer, tensorizer, features, records, batch_size)
        history.append(dict(epoch=epoch+1, loss=loss/tokens, masked_accuracy=100*correct/tokens))
    path = OUT/mode
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    tok.save_pretrained(str(path))
    (path/'history.json').write_text(json.dumps(history, indent=2))
    return history


def batch_beam_transfers():
    """Copy top-k candidates once per decode step before Oscar's Python beam loop."""
    beam_search = CaptionPreTrainedModel._generate_beam_search
    source = textwrap.dedent(inspect.getsource(beam_search))
    marker = '        # next batch beam content'
    if source.count(marker) != 1:
        raise RuntimeError('Unexpected Oscar beam decoder source')
    source = source.replace(marker, '        next_scores = next_scores.cpu()\n'
                                    '        next_words = next_words.cpu()\n' + marker)
    methods = {}
    exec(compile(source, inspect.getfile(beam_search), 'exec'), beam_search.__globals__, methods)
    CaptionPreTrainedModel._generate_beam_search = methods['_generate_beam_search']


def generation_tensorizer(tok):
    return CaptionTensorizer(tok, max_img_seq_length=50, max_seq_length=50, max_seq_a_length=20, is_train=False)


@torch.inference_mode()
def generate(model, tok, visuals):
    tensorizer = generation_tensorizer(tok)
    inputs = make_inputs([example(tensorizer, v) for v in visuals], model.fusion.mode)
    bos, sep, pad, mask = tok.convert_tokens_to_ids([tok.cls_token,tok.sep_token,tok.pad_token,tok.mask_token])
    ids, _ = model(**inputs, is_decode=True, max_length=20, num_beams=5, bos_token_id=bos,
                   eos_token_ids=[sep], pad_token_id=pad, mask_token_id=mask, do_sample=False,
                   temperature=1., top_k=0, top_p=1., repetition_penalty=1., length_penalty=1.,
                   num_return_sequences=1, num_keep_best=1, add_od_labels=True, od_labels_start_posid=40)
    return [tok.decode(sequence[0].tolist(),skip_special_tokens=True).strip() for sequence in ids]


@torch.inference_mode()
def next_word_counts(model, tok, rows, features):
    # Oscar predicts the token at a MASK position with a causal caption mask.
    # Restore the human prefix, then mask exactly one target per forward example.
    tensorizer = CaptionTensorizer(tok, max_img_seq_length=50, max_seq_length=70, max_seq_a_length=40)
    mask = tok.convert_tokens_to_ids([tok.mask_token])[0]
    pending = []
    correct = total = 0
    def count(batch):
        inputs = make_inputs(batch, model.fusion.mode)
        labels = inputs['masked_ids'].reshape(-1)
        _, logits = model(**inputs)[:2]
        return (logits.argmax(1) == labels).sum().item()
    for row in rows:
        visual = features(row['id'])
        caption = row['captions'][0]
        base, _ = example(tensorizer, visual, caption)
        tokens = tok.tokenize(caption)[:38] + [tok.sep_token]
        ids = torch.tensor(tok.convert_tokens_to_ids(tokens))
        original = base[0].clone()
        original[1:1+len(ids)] = ids
        for i, target in enumerate(ids, start=1):
            text = original.clone()
            text[i] = mask
            positions = torch.zeros_like(base[4])
            positions[i] = 1
            pending.append(((text, *base[1:4], positions, target.reshape(1)), visual))
            total += 1
            if len(pending) == 16:
                correct += count(pending)
                pending.clear()
    if pending:
        correct += count(pending)
    return correct, total


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['train','test'], required=True)
    p.add_argument('--mode', choices=['none','gate_xattn'], required=True)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--batch-size', type=int, default=BATCH)
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        p.error('Epochs and batch size must be positive')
    defaults = ('data/vinvl_coco', 'output/vinvl_coco', 'results/vinvl_coco')
    if args.full and any(path.resolve() == Path(default).resolve()
                         for path, default in zip((ROOT, OUT, RESULTS), defaults)):
        p.error('Set separate data, checkpoint, and results directories for --full')
    rows = [r for r in json.loads((ROOT/'manifest.json').read_text()) if r['split'] == args.stage]
    if args.full and len(rows) != {'train': 113287, 'test': 5000}[args.stage]:
        p.error(f'Wrong image count for full {args.stage} split: {len(rows)}')
    cache = ROOT / 'features'
    missing = {row['id'] for row in rows} - {int(path.stem) for path in cache.glob('*.pt')}
    if missing:
        p.error(f'{len(missing)} {args.stage} images are missing cached features')

    @lru_cache(maxsize=256)
    def features(image_id):
        return torch.load(cache / f'{image_id}.pt', map_location='cpu', weights_only=True)

    tok = BertTokenizer.from_pretrained(str(BASE), do_lower_case=True)
    if args.stage == 'train':
        print(train(args.mode, rows, features, tok, args.epochs, args.batch_size))
        return
    if DEVICE == 'mps':
        batch_beam_transfers()
    checkpoint = OUT / args.mode
    files = [checkpoint / 'pytorch_model.bin', checkpoint / 'config.json', BASE / 'vocab.txt']
    if args.mode != 'none':
        files.append(checkpoint / 'hybrid_fusion.pt')
    key = evaluation_key(rows, files)
    model = build_model(args.mode, checkpoint).eval()

    def evaluate_batch(batch):
        correct, total = next_word_counts(model, tok, batch, features)
        captions = []
        for group in chunks(batch, 4):
            captions.extend(generate(model, tok, [features(row['id']) for row in group]))
        return correct, total, captions

    RESULTS.mkdir(parents=True, exist_ok=True)
    report = run_batches(rows, key, RESULTS / f'{args.mode}.resume.json', evaluate_batch)
    write_json(RESULTS / f'{args.mode}.json', report)
    print(args.mode, report['correct'], report['total'], report['predictions'][:2])



if __name__ == '__main__':
    main()

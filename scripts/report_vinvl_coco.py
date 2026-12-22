"""Score the saved Oscar captions and write the COCO comparison graph."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.spice.spice import Spice
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

from scripts.coco_images import ROOT
from scripts.coco_resume import write_json

RESULTS = Path(os.getenv('VINVL_COCO_RESULTS', 'results/vinvl_coco'))
OUT = Path(os.getenv('VINVL_COCO_OUTPUT', 'output/vinvl_coco'))
NAMES = {'none': 'VinVL baseline', 'gate_xattn': 'VinVL + DINOv2'}


def read(path):
    return json.loads(path.read_text())


def report(spice, full=False):
    manifest = read(ROOT/'manifest.json')
    references = {r['id']: [{'caption': c} for c in r['captions']]
                  for r in manifest if r['split'] == 'test'}
    train_count = sum(r['split'] == 'train' for r in manifest)
    if full and (train_count, len(references)) != (113287, 5000):
        raise ValueError('Full scoring requires 113,287 train images and 5,000 test images')
    if full and RESULTS.resolve() == Path('results/vinvl_coco').resolve():
        raise ValueError('Set VINVL_COCO_RESULTS to a distinct full-run results directory')
    tokenizer = PTBTokenizer()
    reference_tokens = tokenizer.tokenize(references)
    runs = {}
    examples = {key: {'image_id': key, 'references': [entry['caption'] for entry in rows]}
                for key, rows in references.items()}
    expected_tokens = None
    for mode in NAMES:
        run = read(RESULTS/f'{mode}.json')
        if not 0 <= run['correct'] <= run['total'] or not run['total']:
            raise ValueError(f'Invalid token counts for {mode}')
        if expected_tokens is not None and run['total'] != expected_tokens:
            raise ValueError('Both models must be scored on the same number of target tokens')
        expected_tokens = run['total']
        captions = {p['image_id']: [{'caption': p['caption']}] for p in run['predictions']}
        if captions.keys() != references.keys() or len(run['predictions']) != len(references):
            raise ValueError(f'Prediction coverage mismatch for {mode}')
        if any(not rows[0]['caption'].strip() for rows in captions.values()):
            raise ValueError(f'Empty generated caption for {mode}')
        predictions = tokenizer.tokenize(captions)
        bleu, _ = Bleu(4).compute_score(reference_tokens, predictions, verbose=0)
        metrics = {f'BLEU-{i}': v for i, v in enumerate(bleu, 1)}
        for name, scorer in [('ROUGE-L', Rouge()), ('CIDEr', Cider()), ('METEOR', Meteor())]:
            metrics[name] = scorer.compute_score(reference_tokens, predictions)[0]
        if spice:
            metrics['SPICE'] = Spice().compute_score(reference_tokens, predictions)[0]
        runs[mode] = {
            'name': NAMES[mode],
            'next_token_accuracy': round(100*run['correct']/run['total'], 2),
            'correct_tokens': run['correct'],
            'target_tokens': run['total'],
            'metrics': {k: round(100*float(v), 2) for k, v in metrics.items()},
            'training': read(OUT/mode/'history.json'),
        }
        for image_id, rows in captions.items():
            examples[image_id][mode] = rows[0]['caption']
    epochs = len(runs['none']['training'])
    summary = dict(dataset='COCO 2014 Karpathy full split' if full else 'COCO 2014 Karpathy sample', seed=42, train_images=train_count,
                   test_images=len(references), epochs=epochs, beam_width=5,
                   initialization='mirrored COCO-fine-tuned Oscar+ Base',
                   detector='VinVL X152-C4', dino='DINOv2 ViT-B/14',
                   sources={
                       'captioner': 'https://huggingface.co/michelecafagna26/vinvl-base-image-captioning',
                       'detector': 'https://huggingface.co/michelecafagna26/vinvl_vg_x152c4',
                       'dino': 'https://huggingface.co/facebook/dinov2-base',
                   }, runs=runs)
    write_json(RESULTS / 'captions.json', list(examples.values()))
    plot(summary)
    write_json(RESULTS / 'scores.json', summary)



def plot(summary):
    runs = list(summary['runs'].values())
    colors = ['#53647d','#6751b8']
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.subplots_adjust(top=.72, bottom=.13, left=.09, right=.97, wspace=.42, hspace=.7)
    fig.text(.055,.94,'VinVL + DINOv2 on MS COCO', size=23, weight='bold', color='#1c2640')
    fig.text(.055,.875,f"{summary['dataset'].removeprefix('COCO 2014 ')} · {summary['train_images']:,} train images · "
             f"{summary['test_images']} test images · {summary['epochs']} fine-tuning epochs", size=12)
    for index, run in enumerate(runs):
        fig.text(.055+index*.22,.811,'●  '+run['name'], color=colors[index], size=12)
    panels = ['Next-token accuracy (%)','BLEU-4','METEOR','ROUGE-L','CIDEr']
    if 'SPICE' in runs[0]['metrics']:
        panels.append('SPICE')
    for ax, metric in zip(axes.flat, panels):
        values = [r['next_token_accuracy'] if metric.startswith('Next') else r['metrics'][metric] for r in runs]
        bars = ax.barh([1,0], values, color=colors, height=.57)
        ax.set_title(metric, loc='left', weight='bold')
        ax.set_ylim(-.6,1.6)
        ax.set_xlim(0,max(1,max(values))*1.25)
        ax.bar_label(bars, fmt='%.2f',padding=5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    if len(panels) < 6:
        ax = axes.flat[-1]
        for run, color in zip(runs, colors):
            history = run['training']
            ax.plot([p['epoch'] for p in history],[p['loss'] for p in history], 'o-',color=color)
        ax.set_title('Training loss', loc='left',weight='bold')
        ax.set_xticks(range(1,summary['epochs']+1))
        ax.set_xlabel('Epoch')
        ax.spines[['top','right']].set_visible(False)
    fig.text(.055,.043,'Accuracy uses a human prefix and WordPiece targets. Caption metrics use all human references and are scaled by 100.',size=10)
    temporary = RESULTS / 'comparison.png.part'
    fig.savefig(temporary, format='png', dpi=180)
    temporary.replace(RESULTS / 'comparison.png')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spice', action='store_true')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    report(args.spice, args.full)

"""Regenerate the local comparison from measured scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(report):
    runs = list(report['runs'].values())
    names = ['BLIP', '+ Global token', '+ Gate', '+ Gate & attention']
    colors = ['#49566e', '#48929e', '#3976b9', '#7044bc']
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    fig.subplots_adjust(top=.79, left=.17, right=.96, bottom=.12, wspace=.63, hspace=.52)
    fig.text(.04, .92, 'Caption quality on Flickr8k', fontsize=22, weight='bold', color='#162641')
    fig.text(.04, .865, f"BLIP with DINOv2 Small  /  {report['train']} training images  /  "
             f"{report['test']} test images  /  seed {report['seed']}", fontsize=12)
    for ax, metric in zip(axes.flat, ['accuracy', 'BLEU-4', 'ROUGE-L', 'CIDEr']):
        vals = [r[metric] for r in runs]
        bars = ax.barh(names, vals, color=colors, height=.62)
        ax.invert_yaxis()
        ax.set_title('Next-token accuracy (%)' if metric == 'accuracy' else metric,
                     loc='left', weight='bold', pad=10)
        ax.set_xlim(0, max(vals + [1]) * 1.24)
        ax.bar_label(bars, fmt='%.2f', padding=5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([])
    fig.text(.04, .042, 'Accuracy uses the first reference with teacher forcing. Caption scores use five references and are scaled by 100.', fontsize=10)
    fig.savefig('results/comparison.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    plot(json.loads(Path('results/local.json').read_text()))

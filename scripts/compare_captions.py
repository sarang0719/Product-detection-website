"""Paired image-level comparisons using the same references for all models."""
import json
import re
from pathlib import Path

import numpy as np
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

from scripts.plot_local import plt


def compare():
    directory = Path('results')
    rows = json.loads((directory/'captions.json').read_text())
    report = json.loads((directory/'local.json').read_text())
    runs = report['runs']
    assert report['test'] == len(rows)

    def clean(s):
        return ' '.join(re.findall(r"\w+(?:'\w+)?", s.lower()))

    refs = {i: list(map(clean, row['references'])) for i, row in enumerate(rows)}
    scores = {}
    for name in runs:
        captions = {i: [clean(row[name])] for i, row in enumerate(rows)}
        scores[name] = {}
        for metric, scorer in [('CIDEr', Cider()), ('ROUGE-L', Rouge())]:
            mean, values = scorer.compute_score(refs, captions)
            assert round(100 * float(mean), 2) == runs[name][metric]
            scores[name][metric] = 100 * values

    stats = {}
    for name in list(runs)[1:]:
        stats[name] = {}
        for metric, values in scores[name].items():
            delta = values - scores['none'][metric]
            rng = np.random.default_rng(42)
            # Resample paired image scores with fixed corpus IDF.
            means = np.concatenate([rng.choice(delta, (100, len(rows))).mean(axis=1) for _ in range(50)])
            stats[name][metric] = dict(delta=round(float(delta.mean()), 2),
                ci95=np.quantile(means, [.025, .975]).round(2).tolist(),
                higher=int((delta > 1e-8).sum()), tied=int((abs(delta) <= 1e-8).sum()),
                lower=int((delta < -1e-8).sum()))
    (directory/'paired.json').write_text(json.dumps(dict(images=len(rows), resamples=5000,
        seed=42, baseline='none', fixed_idf=True, comparisons=stats), indent=2))

    fig, (ax, loss) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(top=.74, left=.15, right=.96, bottom=.26, wspace=.45)
    fig.text(.04, .89, 'How often did captions improve?', fontsize=21, weight='bold', color='#162641')
    fig.text(.04, .81, f"Per-image CIDEr against BLIP on {len(rows):,} Flickr8k test images", fontsize=12)
    labels = ['Global token', 'Gate', 'Gate & attention']
    left = np.zeros(3)
    for key, color in [('higher','#12796d'), ('tied','#53627a'), ('lower','#a84337')]:
        counts = np.array([v['CIDEr'][key] for v in stats.values()])
        bars = ax.barh(labels, counts, left=left, label=key.title(), color=color, height=.65)
        ax.bar_label(bars, label_type='center', color='white')
        left += counts
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.03), ncol=3, frameon=False)
    loss.set_title('Training loss per token', loc='left', weight='bold')
    epochs = list(range(1, report['epochs']+1))
    for name, label, color in zip(stats, labels, ['#237d83', '#3976b9', '#7044bc']):
        loss.plot(epochs, runs[name]['loss'], 'o-', label=label, color=color, linewidth=2.5)
    loss.set_xticks(epochs, [f'Epoch {e}' for e in epochs])
    loss.legend(frameon=False, fontsize=8, ncol=3, loc='upper center',
                bbox_to_anchor=(.5, -.09), columnspacing=1, handlelength=1.5)
    loss.grid(axis='y', alpha=.2)
    for subplot in (ax, loss):
        subplot.spines[:].set_visible(False)
        subplot.tick_params(length=0)
    fig.text(.04, .035, 'Higher CIDEr indicates closer agreement with human captions. Training loss uses a different reference each epoch.', fontsize=10)
    fig.savefig(directory/'analysis.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    compare()

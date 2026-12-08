"""Plot train/validation cross-entropy from saved history.csv; no model inference."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_history(directory):
    directory = Path(directory)
    with (directory / 'history.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream)
                if all(r.get(k) not in (None, '') for k in ('epoch', 'train_loss', 'val_loss', 'macro_f1'))]
    if not rows:
        return None
    epochs = [int(r['epoch']) for r in rows]
    train = [float(r['train_loss']) for r in rows]
    val = [float(r['val_loss']) for r in rows]
    f1 = [float(r['macro_f1']) for r in rows]
    if not all(math.isfinite(v) for v in train + val + f1):
        raise ValueError(f'Non-finite history: {directory}')
    best = epochs[max(range(len(rows)), key=lambda i: f1[i])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax in axes:
        ax.plot(epochs, train, label='Train (with augmentation)')
        ax.plot(epochs, val, label='Validation')
        ax.axvline(best, color='gray', linestyle='--', label=f'Best val macro-F1: epoch {best}')
        ax.set(xlabel='Epoch', ylabel='Cross-entropy loss')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_title('Linear scale')
    if min(train + val) > 0:
        axes[1].set_yscale('log')
        axes[1].set_title('Log scale')
    else:
        axes[1].set_title('Linear scale (zero/nonpositive loss present)')
    fig.suptitle(f'{directory.parent.name}/{directory.name}')
    destination = directory / 'loss_curves.png'
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs'), help='Run directory or parent; recursive search')
    args = parser.parse_args()
    histories = sorted(args.root.rglob('history.csv'))
    if not histories:
        parser.error(f'No history.csv under {args.root}')
    for history in histories:
        result = plot_history(history.parent)
        if result:
            print(result)

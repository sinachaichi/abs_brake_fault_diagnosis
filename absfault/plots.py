# -*- coding: utf-8 -*-

"""Figures of the results."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .simulate import CLASS_NAMES, FS

COLOUR = '#2b6ca3'


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def example_signals(signals, path):
    """One record and its spectrum per class."""
    fig, axes = plt.subplots(len(signals), 2, figsize=(11, 13))
    for (left, right), x, name in zip(axes, signals, CLASS_NAMES):
        left.plot(np.arange(len(x)) / float(FS), x, color=COLOUR, lw=0.4)
        left.set_title(name, fontsize=10, loc='left')
        left.set_ylabel('g')
        left.set_xlim(0, len(x) / float(FS))
        left.set_ylim(-4, 4)
        n = 1024
        parts = (x[:len(x) // n * n] - x.mean()).reshape(-1, n)
        power = (np.abs(np.fft.rfft(parts * np.hanning(n), axis=1)) ** 2
                 ).mean(axis=0)
        right.semilogy(np.fft.rfftfreq(n, 1.0 / FS) / 1000, power,
                       color=COLOUR, lw=1)
        right.set_xlim(0, 10)
        right.set_ylim(1e-2, 1e4)
        right.set_ylabel('power')
        for ax in (left, right):
            ax.tick_params(labelsize=8)
            ax.locator_params(axis='x', nbins=6)
    axes[-1][0].set_xlabel('time (s)')
    axes[-1][1].set_xlabel('frequency (kHz)')
    _save(fig, path)


def confusion(matrix, path):
    share = 100.0 * matrix / matrix.sum(axis=1)[:, None]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(share, cmap='Blues', vmin=0, vmax=100, interpolation='nearest')
    for i in range(len(share)):
        for j in range(len(share)):
            ax.text(j, i, '%.0f' % share[i, j], ha='center', va='center',
                    color='white' if share[i, j] > 55 else 'black')
    ax.set_xticks(range(len(share)))
    ax.set_yticks(range(len(share)))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha='right')
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title('Ensemble, percent of each true class')
    _save(fig, path)


def accuracy_bars(names, mean, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(np.arange(len(names)), mean, 0.6, color=COLOUR, align='center')
    for i, value in enumerate(mean):
        ax.text(i, 4, '%.1f' % value, ha='center', color='white')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 100)
    ax.set_ylabel('accuracy (%)')
    ax.set_title('Accuracy on unseen sessions')
    _save(fig, path)


def severity_curve(edges, accuracy, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    centres = (np.asarray(edges[:-1]) + np.asarray(edges[1:])) / 2.0
    ax.plot(centres, accuracy, 'o-', color=COLOUR)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 102)
    ax.set_xlabel('fault severity')
    ax.set_ylabel('accuracy (%)')
    ax.set_title('Ensemble accuracy by fault severity')
    ax.grid(True, alpha=0.4)
    _save(fig, path)

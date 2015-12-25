# -*- coding: utf-8 -*-

"""Figures in the style of chapter 4 of the thesis."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_classes(predicted, labels, title, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(1, len(labels) + 1)
    ax.plot(x, np.asarray(predicted) + 1, 'ro', mfc='none', mec='r',
            label='Class Estimation')
    ax.plot(x, np.asarray(labels) + 1, 'k.', label='Real Class')
    ax.set_xlim(0, len(labels) + 1)
    ax.set_ylim(0, 9)
    ax.set_title(title)
    ax.set_xlabel('Test Samples')
    ax.set_ylabel('Class Labels')
    ax.legend(loc='upper right', ncol=2, numpoints=1)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_curve(curve, xlabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(curve) + 1), 100 * np.asarray(curve), 'r.--')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Efficiency (%)')
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)

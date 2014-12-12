# -*- coding: utf-8 -*-

"""Target coding shared by the two networks."""
import numpy as np


def one_hot(y, n_classes):
    """Labels 0..n_classes-1 as rows with a single 1."""
    targets = np.zeros((len(y), n_classes))
    targets[np.arange(len(y)), y] = 1
    return targets


def to_probability(scores):
    """Network outputs clipped at zero and scaled to a sum of one."""
    p = np.clip(scores, 1e-6, None)
    return p / p.sum(axis=1)[:, None]

# -*- coding: utf-8 -*-

"""Cross validation by session."""
import numpy as np


def group_folds(groups, n_folds, rng):
    """Yield (train, test) indices. No session is in both parts."""
    for part in np.array_split(rng.permutation(np.unique(groups)), n_folds):
        inside = np.in1d(groups, part)
        yield np.where(~inside)[0], np.where(inside)[0]

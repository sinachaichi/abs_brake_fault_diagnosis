# -*- coding: utf-8 -*-

"""Simulated feature set for the method of the thesis.

data/thesis_simulated.mat holds 490 training and 210 test records, reduced
to ten principal components.
"""
import os

import numpy as np
from scipy.io import loadmat, savemat

from .. import simulate
from ..denoise import denoise
from ..reduction import Standardizer
from ..targets import one_hot
from . import features

N_CLASSES = len(simulate.CLASS_NAMES)


def load(path):
    """Return X, y, X_test, y_test. Labels start at 0."""
    mat = loadmat(path)
    return (mat['firstInputs'].T.astype(float),
            mat['firstLabels'].ravel().astype(int) - 1,
            mat['finalTests'].T.astype(float),
            mat['finalLabels'].ravel().astype(int) - 1)


class PrincipalComponents(object):
    """The first components of the standardised features, not whitened."""

    def __init__(self, n_components=10):
        self.n_components = n_components

    def fit(self, X):
        self.scaler_ = Standardizer().fit(X)
        vt = np.linalg.svd(self.scaler_.transform(X), full_matrices=False)[2]
        self.components_ = vt[:self.n_components]
        return self

    def transform(self, X):
        return np.dot(self.scaler_.transform(X), self.components_.T)


def session_features(job):
    """Table 4-2 features of the denoised records of one session."""
    index, n_records, seed = job
    rows, labels = [], []
    for x, fault, _ in simulate.generate_session(index, n_records, seed):
        rows.append(list(features.extract(denoise(x)[0]).values()))
        labels.append(fault)
    return np.array(rows), np.array(labels)


def split_sessions(parts, n_test, seed=0, n_components=10):
    """Whole sessions go to the test set. The PCA only sees training data."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(parts))
    test, train = order[:n_test], order[n_test:]
    X, y = [np.concatenate([parts[k][i] for k in train]) for i in (0, 1)]
    Xt, yt = [np.concatenate([parts[k][i] for k in test]) for i in (0, 1)]
    pca = PrincipalComponents(n_components).fit(X)
    mixed = rng.permutation(len(yt))
    return pca.transform(X), y, pca.transform(Xt)[mixed], yt[mixed]


def save(path, X, y, Xt, yt):
    savemat(path, {
        'firstInputs': X.T, 'firstLabels': y[None, :] + 1,
        'firstTargets': one_hot(y, N_CLASSES).T,
        'finalTests': Xt.T, 'finalLabels': yt[None, :] + 1,
        'finalTargets': one_hot(yt, N_CLASSES).T,
        'note': 'SIMULATED DATA.'}, do_compression=True, oned_as='column')


def make_simulated(path, mapper=map, n_sessions=20, n_records=5, seed=3):
    """100 records per class, 70 for training and 30 for the test."""
    parts = list(mapper(session_features,
                        [(k, n_records, seed) for k in range(n_sessions)]))
    save(path, *split_sessions(parts, int(round(0.3 * n_sessions))))
    return os.path.abspath(path)

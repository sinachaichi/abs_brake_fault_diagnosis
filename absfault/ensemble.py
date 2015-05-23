# -*- coding: utf-8 -*-

"""Four base classifiers combined by decision trees.

Base classifiers: naive Bayes, k nearest neighbours, MLP and RBF network.
Their parameters are chosen by cross validation on the training sessions. The
trees are trained on the features and on the cross validated class
probabilities, so they never see an output for a sample that the base
classifier was trained on.
"""
from multiprocessing import Pool

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from .mlp import MLP
from .nbc import KernelNaiveBayes
from .preprocess import PCA, Discriminant
from .rbf import RBFNetwork

NAMES = ['NBC', 'kNN', 'MLP', 'RBF']
GRIDS = {
    'NBC': [1.0, 2.0],
    'kNN': [7, 15, 31],
    'MLP': [15, 30],
    'RBF': [(60, 3.0), (120, 3.0), (120, 6.0)],
}


def make_base(name, value, seed):
    if name == 'NBC':
        return KernelNaiveBayes(value)
    if name == 'kNN':
        return KNeighborsClassifier(n_neighbors=value, weights='distance')
    if name == 'MLP':
        return MLP(value, seed=seed)
    return RBFNetwork(*value)


def group_folds(groups, n_folds, rng):
    """Yield (train, test) indices. No session is in both parts."""
    for part in np.array_split(rng.permutation(np.unique(groups)), n_folds):
        inside = np.in1d(groups, part)
        yield np.where(~inside)[0], np.where(inside)[0]


class Projector(object):
    """PCA for the MLP, class discriminants for the distance based methods."""

    def fit(self, X, y):
        self.pca_ = PCA(share=0.99).fit(X)
        self.discriminant_ = Discriminant().fit(X, y)
        return self

    def transform(self, X):
        near = self.discriminant_.transform(X)
        return {'MLP': self.pca_.transform(X), 'NBC': near, 'kNN': near,
                'RBF': near}


def _cross_validate(job):
    name, value, seed, y, folds = job
    p = np.zeros((len(y), int(y.max()) + 1))
    for train, test, A, B in folds:
        model = make_base(name, value, seed).fit(A[name], y[train])
        p[test] = model.predict_proba(B[name])
    return p


class EnsembleClassifier(object):

    def __init__(self, n_folds=4, n_trees=300, seed=0, jobs=1):
        self.n_folds = n_folds
        self.n_trees = n_trees
        self.seed = seed
        self.jobs = jobs

    def fit(self, X, y, groups):
        rng = np.random.RandomState(self.seed)
        folds = []
        for train, test in group_folds(groups, self.n_folds, rng):
            projector = Projector().fit(X[train], y[train])
            folds.append((train, test, projector.transform(X[train]),
                          projector.transform(X[test])))
        work = [(n, v, self.seed, y, folds) for n in NAMES for v in GRIDS[n]]
        if self.jobs > 1:
            pool = Pool(self.jobs)
            results = pool.map(_cross_validate, work, chunksize=1)
            pool.close()
            pool.join()
        else:
            results = [_cross_validate(w) for w in work]

        self.projector_ = Projector().fit(X, y)
        Z = self.projector_.transform(X)
        self.chosen_, self.cv_score_, self.base_ = {}, {}, {}
        inner = []
        for name in NAMES:
            best = None
            for (n, value, _, _, _), p in zip(work, results):
                score = np.mean(np.argmax(p, axis=1) == y)
                if n == name and (best is None or score > best[0]):
                    best = (score, value, p)
            self.cv_score_[name], self.chosen_[name] = best[:2]
            inner.append(best[2])
            self.base_[name] = make_base(name, best[1],
                                         self.seed).fit(Z[name], y)

        S = np.hstack(inner + [X])
        self.trees_ = RandomForestClassifier(
            n_estimators=self.n_trees, min_samples_leaf=2,
            random_state=self.seed, n_jobs=self.jobs).fit(S, y)
        return self

    def predict_base(self, X):
        """Dict of class probabilities, one entry per base classifier."""
        Z = self.projector_.transform(X)
        return dict((n, self.base_[n].predict_proba(Z[n])) for n in NAMES)

    def predict_proba(self, X, base=None):
        base = base or self.predict_base(X)
        return self.trees_.predict_proba(
            np.hstack([base[n] for n in NAMES] + [X]))

    def predict(self, X, base=None):
        return np.argmax(self.predict_proba(X, base), axis=1)

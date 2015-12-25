# -*- coding: utf-8 -*-

"""Three ways to train and score the system.

thesis:  the procedure of the thesis. Parameters are picked by the efficiency
         on the 210 test records, and the final trees are trained on 70
         percent of those records and then scored on all 210. The trees have
         seen most of the answers, so the result is optimistic.
holdout: the same classifiers, but parameters are picked on a validation part
         of the training records, the trees are trained on cross validated
         outputs for the training records, and the test records are used
         once, at the end.
boosted: gradient boosted decision trees on the features, trained on the
         training records only. The settings come from cross validation on
         the training records.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

from ..mlp import MLP
from ..nbc import KernelNaiveBayes
from ..rbf import RBFNetwork
from .ensemble import fit_trees, mode_rows, predict_mode, select_outputs

NAMES = ['NBC', 'kNN', 'MLP', 'RBF']


def make_classifier(name, value, seed, n_samples):
    """value runs over 1..n: neighbours, neurons, or a kernel width step."""
    if name == 'NBC':
        return KernelNaiveBayes(width=0.02 * value)
    if name == 'kNN':
        return KNeighborsClassifier(n_neighbors=min(value, n_samples))
    if name == 'MLP':
        return MLP(value, seed=seed)
    return RBFNetwork(value)


def efficiency(predicted, labels):
    return float(np.mean(predicted == labels))


def _fit_predict(name, value, X, y, X_eval, rng):
    model = make_classifier(name, value, rng.randint(2 ** 31 - 1), len(y))
    return model.fit(X, y).predict(X_eval)


def _sweep(name, X, y, X_eval, y_eval, n_values, rng, resample):
    """Efficiency and output for every parameter value."""
    scores, outputs = [], []
    for value in range(1, n_values + 1):
        rows = np.arange(len(y))
        if resample:
            rows = rng.permutation(len(y))[:int(round(0.7 * len(y)))]
        outputs.append(_fit_predict(name, value, X[rows], y[rows], X_eval,
                                    rng))
        scores.append(efficiency(outputs[-1], y_eval))
    return np.array(scores), outputs


def run_thesis(X, y, Xt, yt, rng, n_values=100, n_outputs=10):
    base, weights = {}, []
    for name in NAMES:
        columns = []
        for _ in range(n_outputs):
            curve, outputs = _sweep(name, X, y, Xt, yt, n_values, rng, True)
            columns.append(outputs[int(np.argmax(curve))])
        columns = np.array(columns).T
        final = mode_rows(columns)
        weights.append(efficiency(final, yt))
        base[name] = {'curve': curve, 'columns': columns, 'final': final}
    picks = select_outputs(weights, n_outputs, rng)
    votes = np.hstack([base[n]['columns'][:, p]
                       for n, p in zip(NAMES, picks)])
    trees = fit_trees(votes, yt, rng)
    return {'base': base, 'final': predict_mode(trees, votes),
            'tree': trees[0]}


def run_holdout(X, y, Xt, yt, rng, n_values=100, n_outputs=10, n_folds=5):
    base, weights = {}, []
    for name in NAMES:
        inner, outer, scores = [], [], []
        for _ in range(n_outputs):
            order = rng.permutation(len(y))
            cut = int(round(0.7 * len(y)))
            fit, val = order[:cut], order[cut:]
            curve = _sweep(name, X[fit], y[fit], X[val], y[val], n_values,
                           rng, False)[0]
            value = int(np.argmax(curve)) + 1
            scores.append(curve.max())
            column = np.zeros(len(y), dtype=int)
            for fold in np.array_split(rng.permutation(len(y)), n_folds):
                rest = np.setdiff1d(np.arange(len(y)), fold)
                column[fold] = _fit_predict(name, value, X[rest], y[rest],
                                            X[fold], rng)
            inner.append(column)
            outer.append(_fit_predict(name, value, X, y, Xt, rng))
        weights.append(np.mean(scores))
        base[name] = {'curve': curve, 'columns': np.array(outer).T,
                      'inner': np.array(inner).T,
                      'final': mode_rows(np.array(outer).T)}
    picks = select_outputs(weights, n_outputs, rng)
    train, test = [np.hstack([base[n][part][:, p]
                              for n, p in zip(NAMES, picks)])
                   for part in ('inner', 'columns')]
    trees = fit_trees(train, y, rng)
    return {'base': base, 'final': predict_mode(trees, test),
            'tree': trees[0]}


def boosted_trees(seed):
    return GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.5,
        max_features=0.5, random_state=seed)


def run_boosted(X, y, Xt, yt, rng, n_values=None, n_outputs=None):
    model = boosted_trees(rng.randint(2 ** 31 - 1)).fit(X, y)
    return {'base': {}, 'final': model.predict(Xt), 'tree': None}

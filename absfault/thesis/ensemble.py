# -*- coding: utf-8 -*-

"""Decision tree and mode function on top of the base classifier outputs."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier


def mode_rows(votes):
    """Most frequent label in each row; the smallest label wins a tie."""
    votes = np.asarray(votes, dtype=int)
    return np.array([np.argmax(np.bincount(row)) for row in votes])


def select_outputs(efficiencies, n_outputs, rng):
    """Pick round(efficiency * n_outputs) output columns per classifier.

    At least one is kept, so the trees always have an input.
    """
    return [np.sort(rng.permutation(n_outputs)[
        :max(1, int(round(e * n_outputs)))]) for e in efficiencies]


def fit_trees(features, labels, rng, n_trees=10, train_ratio=0.7):
    """Trees with a random split and a random minimum parent size."""
    n_train = int(round(train_ratio * len(labels)))
    trees = []
    for _ in range(n_trees):
        rows = rng.permutation(len(labels))[:n_train]
        # A parent size of 1 and of 2 give the same tree.
        tree = DecisionTreeClassifier(
            min_samples_split=max(2, rng.randint(1, 4)),
            random_state=rng.randint(2 ** 31 - 1))
        trees.append(tree.fit(features[rows], labels[rows]))
    return trees


def predict_mode(trees, features):
    return mode_rows(np.array([t.predict(features) for t in trees]).T)

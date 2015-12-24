# -*- coding: utf-8 -*-

"""k-means and fuzzy c-means, used to place the centres of an RBF network.

The equation numbers refer to chapter 3 of the thesis.
"""
import numpy as np
from scipy.spatial.distance import cdist


def k_means(X, n_clusters, seed=0, n_starts=5, max_iter=200, tol=1e-6):
    """Return (centres, labels, cost) of the best start (eq. 3.53 to 3.58)."""
    rng = np.random.RandomState(seed)
    best = None
    for _ in range(n_starts):
        centres = X[rng.permutation(len(X))[:n_clusters]].astype(float)
        previous = np.inf
        for _ in range(max_iter):
            distance = cdist(X, centres, 'sqeuclidean')
            labels = np.argmin(distance, axis=1)
            cost = distance[np.arange(len(X)), labels].sum()
            if previous - cost <= tol * cost:
                break
            previous = cost
            for k in range(n_clusters):
                if (labels == k).any():
                    centres[k] = X[labels == k].mean(axis=0)
        if best is None or cost < best[2]:
            best = (centres, labels, cost)
    return best


def fuzzy_c_means(X, n_clusters, m=2.0, seed=0, max_iter=300, tol=1e-6):
    """Return (centres, membership, cost) (eq. 3.59 to 3.62)."""
    rng = np.random.RandomState(seed)
    U = rng.rand(n_clusters, len(X)) + 1e-3
    U /= U.sum(axis=0)
    previous = np.inf
    for _ in range(max_iter):
        weight = U ** m
        centres = np.dot(weight, X) / weight.sum(axis=1)[:, None]
        distance = np.maximum(cdist(centres, X, 'sqeuclidean'), 1e-20)
        cost = np.sum(weight * distance)
        if abs(previous - cost) <= tol * cost:
            break
        previous = cost
        # Dividing by the smallest distance first avoids an overflow.
        ratio = (distance / distance.min(axis=0)) ** (-1.0 / (m - 1))
        U = ratio / ratio.sum(axis=0)
    return centres, U, cost
